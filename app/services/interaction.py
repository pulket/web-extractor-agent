import asyncio
import re
from typing import List, Optional
from urllib.parse import urlparse

from app.config import Settings
from app.models import InteractionPlan, InteractionStep, InteractionTrace, NetworkCall, SiteSnapshot
from app.services.crawler import StructureAgent, _is_text_like


SEARCH_SELECTORS = [
    'input[type="search"]',
    'input[name="q"]',
    'input[name="s"]',
    'input[name*="search" i]',
    'input[id*="search" i]',
    'input[class*="search" i]',
    'input[placeholder*="search" i]',
    'textarea[name*="search" i]',
    'textarea[placeholder*="search" i]',
]

DANGEROUS_ACTION_WORDS = {
    "login",
    "log in",
    "sign in",
    "signup",
    "sign up",
    "password",
    "checkout",
    "payment",
    "pay",
    "buy",
    "cart",
    "delete",
    "remove",
    "admin",
    "account",
    "subscribe",
    "order",
    "place order",
}


class BrowserActionExecutor:
    """Executes a constrained interaction plan and returns a post-action snapshot.

    The LLM never runs code here. It can only choose from a small action DSL
    that this executor validates and performs with Playwright.
    """

    def __init__(self, settings: Settings):
        self.settings = settings

    async def run(
        self,
        session_id: str,
        url: str,
        goal: str,
        plan: InteractionPlan,
        *,
        max_steps: int = 8,
        on_event=None,
    ) -> SiteSnapshot:
        from playwright.async_api import TimeoutError as PlaywrightTimeoutError
        from playwright.async_api import async_playwright

        network_calls: List[NetworkCall] = []
        traces: List[InteractionTrace] = []

        def trace(idx: int, step: InteractionStep, status: str, detail: str = ""):
            item = InteractionTrace(step=idx, action=step.action, status=status, detail=detail[:400])
            traces.append(item)
            if on_event:
                on_event("interaction_step", item.model_dump())

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent="OpenExtractorAgent/0.3 (+local research tool)",
                viewport={"width": 1366, "height": 900},
                service_workers="block",
            )
            page = await context.new_page()

            async def on_response(response):
                request = response.request
                if request.resource_type not in {"xhr", "fetch", "document", "script", "eventsource"}:
                    return
                headers = response.headers
                content_type = headers.get("content-type", "")
                response_sample = None
                if request.resource_type in {"xhr", "fetch", "eventsource"} and _is_text_like(content_type):
                    try:
                        response_sample = (await response.text())[:2500]
                    except Exception:
                        response_sample = None
                network_calls.append(
                    NetworkCall(
                        method=request.method,
                        url=response.url,
                        resource_type=request.resource_type,
                        status=response.status,
                        content_type=content_type,
                        post_data=(request.post_data or "")[:1000] if request.post_data else None,
                        response_sample=response_sample,
                    )
                )

            page.on("response", on_response)
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=self.settings.request_timeout_seconds * 1000)
                await _soft_networkidle(page, self.settings.request_timeout_seconds)
            except Exception:
                # Keep going if the page is partially loaded; many ecommerce sites leave long-polling open.
                pass

            base_host = urlparse(page.url or url).netloc
            actions = plan.actions[: max(0, max_steps)]
            for idx, step in enumerate(actions, start=1):
                if _looks_dangerous(step):
                    trace(idx, step, "skipped", "Skipped potentially destructive/auth/payment action.")
                    continue
                try:
                    await self._run_step(page, step, plan.search_query or _infer_query(goal))
                    await _soft_networkidle(page, self.settings.request_timeout_seconds)
                    if urlparse(page.url).netloc and urlparse(page.url).netloc != base_host:
                        trace(idx, step, "warning", f"Action navigated to another host: {page.url}")
                    else:
                        trace(idx, step, "done", step.reason or "ok")
                except PlaywrightTimeoutError as exc:
                    trace(idx, step, "error", f"timeout: {exc}")
                except Exception as exc:
                    trace(idx, step, "error", f"{type(exc).__name__}: {exc}")

            html = (await page.content())[: self.settings.max_html_chars]
            final_url = page.url
            await browser.close()

        snapshot = StructureAgent(self.settings)._build_snapshot(session_id, url, final_url, html, network_calls)
        snapshot.interaction_plan = plan
        snapshot.interaction_trace = traces
        snapshot.notes.append(
            f"Autonomous browser interaction ran {len(actions)} planned step(s); "
            f"{sum(1 for t in traces if t.status == 'done')} completed."
        )
        return snapshot

    async def _run_step(self, page, step: InteractionStep, search_query: str):
        action = step.action.lower().strip()
        if action == "search":
            await _auto_search(page, step.value or search_query)
            return
        if action == "click":
            locator = _locator_for_step(page, step)
            await locator.first.click(timeout=8000)
            return
        if action == "fill":
            locator = _locator_for_step(page, step)
            await locator.first.fill(step.value or search_query, timeout=8000)
            return
        if action == "press":
            key = step.key or step.value or "Enter"
            if step.selector or step.role or step.text:
                await _locator_for_step(page, step).first.press(key, timeout=8000)
            else:
                await page.keyboard.press(key)
            return
        if action == "select":
            await _locator_for_step(page, step).first.select_option(step.value, timeout=8000)
            return
        if action == "scroll":
            await page.mouse.wheel(0, int(step.value or 900))
            await page.wait_for_timeout(max(250, step.wait_ms or 800))
            return
        if action == "wait":
            await page.wait_for_timeout(max(250, min(step.wait_ms or 1200, 8000)))
            return
        if action == "snapshot":
            return
        raise ValueError(f"Unsupported interaction action: {step.action}")


def _locator_for_step(page, step: InteractionStep):
    if step.selector:
        return page.locator(step.selector)
    if step.role and step.text:
        return page.get_by_role(step.role, name=re.compile(re.escape(step.text), re.I))
    if step.text:
        return page.get_by_text(re.compile(re.escape(step.text), re.I))
    if step.action.lower() == "fill":
        return _first_search_locator(page)
    raise ValueError("Interaction step needs selector, role+text, or text.")


async def _auto_search(page, query: str):
    if not query:
        raise ValueError("No search query was available for auto search.")

    field = await _find_visible_search_field(page)
    if field is None:
        await _click_search_opener(page)
        await page.wait_for_timeout(500)
        field = await _find_visible_search_field(page)

    if field is None:
        raise ValueError("Could not find a visible search input.")

    await field.fill(query, timeout=8000)
    await field.press("Enter", timeout=8000)


def _first_search_locator(page):
    return page.locator(", ".join(SEARCH_SELECTORS))


async def _find_visible_search_field(page):
    for selector in SEARCH_SELECTORS:
        locator = page.locator(selector)
        try:
            count = min(await locator.count(), 8)
        except Exception:
            continue
        for idx in range(count):
            candidate = locator.nth(idx)
            try:
                if await candidate.is_visible(timeout=500):
                    return candidate
            except Exception:
                continue
    return None


async def _click_search_opener(page):
    candidates = [
        page.get_by_role("button", name=re.compile("search|find", re.I)),
        page.get_by_role("link", name=re.compile("search|find", re.I)),
        page.locator('[aria-label*="search" i], [title*="search" i], button[class*="search" i], a[class*="search" i]'),
    ]
    for locator in candidates:
        try:
            if await locator.count() > 0:
                await locator.first.click(timeout=5000)
                return
        except Exception:
            continue


async def _soft_networkidle(page, timeout_seconds: int):
    try:
        await page.wait_for_load_state("networkidle", timeout=min(timeout_seconds * 1000, 12000))
    except Exception:
        await page.wait_for_timeout(800)


def _looks_dangerous(step: InteractionStep) -> bool:
    text = " ".join([step.action, step.selector, step.role, step.text, step.value, step.reason]).lower()
    if step.action.lower() in {"search", "fill", "press", "wait", "scroll", "snapshot", "select"}:
        return False
    return any(word in text for word in DANGEROUS_ACTION_WORDS)


def _infer_query(goal: str) -> str:
    quoted = re.findall(r"['\"]([^'\"]{2,80})['\"]", goal)
    if quoted:
        return quoted[0].strip()
    patterns = [
        r"\bsearch(?:\s+for)?\s+(.+?)(?:\s+(?:and|then|from|on|in)\b|$)",
        r"\bfind\s+(.+?)(?:\s+(?:and|then|from|on|in)\b|$)",
        r"\bfor\s+(.+?)(?:\s+(?:products?|items?|results?|data)\b|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, goal, re.I)
        if match:
            query = re.sub(r"\b(extract|scrape|get|all|the|products?|items?|data|details?)\b", " ", match.group(1), flags=re.I)
            query = re.sub(r"\s+", " ", query).strip(" .,:;-")
            if 2 <= len(query) <= 80:
                return query
    return ""
