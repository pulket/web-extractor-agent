import asyncio
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from app.models import ExtractionPlan, GeneratedScript, InteractionPlan, InteractionStep, ScriptRunResult, SiteSnapshot
from app.services.llm_client import LLMClient
from app.services.script_runner import build_safe_fallback_script


OUTPUT_FORMAT_KEYWORDS = {
    "csv": ["csv", "comma separated"],
    "excel": ["excel", "xlsx", "xls", "spreadsheet"],
    "html": ["html table", "as html", "html output"],
    "table": ["table", "tabular", "rows and columns"],
    "markdown": ["markdown", " md ", "as md"],
    "json": ["json"],
}


def detect_output_format(goal: str) -> str:
    g = f" {goal.lower()} "
    for fmt, keys in OUTPUT_FORMAT_KEYWORDS.items():
        for k in keys:
            if k in g:
                return fmt
    return "auto"


def detect_page_intent(goal: str) -> Optional[int]:
    """Try to infer a page-count intent from the goal text. Returns None if unclear."""
    g = goal.lower()
    m = re.search(r"(\d{1,4})\s+pages?", g)
    if m:
        return int(m.group(1))
    if any(p in g for p in ["all pages", "every page", "all the pages", "whole site", "entire site"]):
        return 50
    return None


def build_goal_memory(
    goal: str,
    snapshot: SiteSnapshot,
    *,
    output_format: str = "auto",
    max_pages: int = 1,
) -> Dict[str, Any]:
    """Create a compact mission brief that every later agent receives."""
    query = infer_search_query(goal)
    likely_interaction = goal_likely_needs_interaction(goal, snapshot)
    fields = []
    goal_lower = goal.lower()
    for candidate in [
        "name",
        "title",
        "price",
        "rating",
        "reviews",
        "availability",
        "stock",
        "image",
        "url",
        "link",
        "description",
        "sku",
        "category",
        "date",
        "author",
        "email",
        "phone",
        "address",
    ]:
        if candidate in goal_lower:
            fields.append(candidate)

    success_criteria = [
        "Return final extracted data, not only generated code.",
        "Use rendered DOM, visible network calls, forms, and crawled pages as evidence.",
        "If the target data is behind search/filter UI, interact with the page first and scrape the post-interaction state.",
        "If extraction fails, return a concrete reason plus attempted selectors/endpoints.",
    ]
    if output_format and output_format != "auto":
        success_criteria.append(f"Prefer output format: {output_format}.")
    if max_pages > 1:
        success_criteria.append(f"Respect the crawl budget of up to {max_pages} pages unless the site blocks it.")

    return {
        "goal": goal,
        "target_site": snapshot.final_url or snapshot.requested_url,
        "requested_output_format": output_format,
        "max_pages": max_pages,
        "query": query,
        "field_hints": fields,
        "likely_needs_interaction": likely_interaction,
        "constraints": [
            "Only public/crawlable content is in scope.",
            "Do not bypass login, CAPTCHA, paywalls, or bot protections.",
            "Do not perform destructive, payment, account, cart, checkout, or admin actions.",
        ],
        "success_criteria": success_criteria,
        "progress": ["Initial goal memory created."],
    }


def infer_search_query(goal: str) -> str:
    quoted = re.findall(r"['\"]([^'\"]{2,80})['\"]", goal)
    if quoted:
        return quoted[0].strip()
    patterns = [
        r"\bsearch(?:\s+for)?\s+(.+?)(?:\s+(?:and|then|from|on|in|with|return|extract|scrape)\b|$)",
        r"\bfind\s+(.+?)(?:\s+(?:and|then|from|on|in|with|return|extract|scrape)\b|$)",
        r"\blook\s+for\s+(.+?)(?:\s+(?:and|then|from|on|in|with|return|extract|scrape)\b|$)",
        r"\bquery\s+(.+?)(?:\s+(?:and|then|from|on|in|with|return|extract|scrape)\b|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, goal, re.I)
        if not match:
            continue
        query = re.sub(
            r"\b(extract|scrape|get|all|every|the|products?|items?|results?|data|details?|list|table|csv|json)\b",
            " ",
            match.group(1),
            flags=re.I,
        )
        query = re.sub(r"\s+", " ", query).strip(" .,:;-")
        if 2 <= len(query) <= 80:
            return query
    return ""


def goal_likely_needs_interaction(goal: str, snapshot: SiteSnapshot) -> bool:
    g = goal.lower()
    if any(word in g for word in ["search", "find", "filter", "sort", "click", "select", "type", "enter", "query"]):
        return True
    html_lower = (snapshot.html or "").lower()
    if any(marker in html_lower for marker in ["type=\"search\"", "aria-label=\"search", "placeholder=\"search"]):
        return True
    if any("search" in form.action.lower() or any("search" in f.lower() or f.lower() in {"q", "s"} for f in form.fields) for form in snapshot.forms):
        return True
    return False


CONTEXT_HTML_LIMIT = 14000
CONTEXT_ELEMENT_LIMIT = 18
CONTEXT_RESPONSE_LIMIT = 3500


def _compact_text(value: str, limit: int = 700) -> str:
    return re.sub(r"\s+", " ", value or "").strip()[:limit]


def _tag_signature(tag) -> str:
    attrs = []
    for key in ["id", "class", "role", "itemtype", "data-testid", "data-test", "aria-label"]:
        val = tag.get(key)
        if not val:
            continue
        if isinstance(val, list):
            val = " ".join(val[:6])
        attrs.append(f'{key}="{str(val)[:160]}"')
    attr_text = (" " + " ".join(attrs)) if attrs else ""
    return f"<{tag.name}{attr_text}>"


def _selector_for_tag(tag) -> str:
    if tag.get("id"):
        return f"{tag.name}#{tag.get('id')}"
    classes = tag.get("class") or []
    if classes:
        return f"{tag.name}." + ".".join(str(c) for c in classes[:4])
    return tag.name


def _extract_dom_context(snapshot: SiteSnapshot, goal: str) -> Dict[str, Any]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(snapshot.html or "", "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    goal_terms = [t for t in re.findall(r"[a-zA-Z0-9_₹£$€.-]{3,}", goal.lower()) if t not in {"extract", "from", "with", "and", "the", "all", "page", "pages", "json", "csv", "table"}]

    candidates = []
    seen: set[Tuple[str, str]] = set()
    selector_query = ", ".join([
        "article", "li", "tr", "section", "div[class]", "main", "form", "table", "[itemscope]",
        "[class*=product]", "[class*=card]", "[class*=item]", "[class*=result]", "[class*=listing]", "[class*=row]",
    ])
    for tag in soup.select(selector_query):
        text = _compact_text(tag.get_text(" ", strip=True), 900)
        if len(text) < 25 and tag.name not in {"form", "table"}:
            continue
        html = str(tag)[:1600]
        selector = _selector_for_tag(tag)
        key = (selector, text[:120])
        if key in seen:
            continue
        seen.add(key)
        score = 0
        lower = text.lower()
        for term in goal_terms:
            if term in lower:
                score += 3
        if tag.name in {"article", "tr", "form", "table"}:
            score += 2
        if any(word in selector.lower() for word in ["product", "card", "item", "result", "listing", "row"]):
            score += 2
        candidates.append({
            "selector_hint": selector,
            "tag": _tag_signature(tag),
            "score": score,
            "text": text,
            "html_sample": html,
        })
    candidates.sort(key=lambda x: x["score"], reverse=True)

    tables = []
    for table in soup.select("table")[:8]:
        rows = []
        for tr in table.select("tr")[:8]:
            cells = [_compact_text(c.get_text(" ", strip=True), 180) for c in tr.select("th, td")[:12]]
            if cells:
                rows.append(cells)
        if rows:
            tables.append({"selector_hint": _selector_for_tag(table), "rows": rows, "html_sample": str(table)[:1800]})

    json_ld = []
    full = BeautifulSoup(snapshot.html or "", "html.parser")
    for script in full.select('script[type="application/ld+json"]')[:8]:
        json_ld.append(_compact_text(script.get_text(" ", strip=True), 2200))

    forms = []
    for form in full.select("form")[:8]:
        forms.append({"selector_hint": _selector_for_tag(form), "html_sample": str(form)[:2200]})

    return {
        "html_head_sample": (snapshot.html or "")[:CONTEXT_HTML_LIMIT],
        "candidate_elements": candidates[:CONTEXT_ELEMENT_LIMIT],
        "tables": tables,
        "json_ld_blocks": json_ld,
        "forms_html": forms,
    }


def _json_preview(raw: str) -> Any:
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except Exception:
        return None

    def shrink(v, depth=0):
        if depth > 3:
            return "..."
        if isinstance(v, dict):
            return {str(k): shrink(val, depth + 1) for k, val in list(v.items())[:24]}
        if isinstance(v, list):
            return [shrink(x, depth + 1) for x in v[:4]] + ([f"... {len(v) - 4} more"] if len(v) > 4 else [])
        if isinstance(v, str):
            return v[:300]
        return v
    return shrink(value)


def _extract_api_context(snapshot: SiteSnapshot) -> Dict[str, Any]:
    ranked = []
    for call in snapshot.network_calls:
        content = (call.content_type or "").lower()
        sample = call.response_sample or ""
        score = 0
        if call.resource_type in {"fetch", "xhr", "eventsource"}:
            score += 4
        if "json" in content:
            score += 4
        if sample:
            score += 2
        if any(word in call.url.lower() for word in ["api", "graphql", "search", "product", "item", "listing", "data"]):
            score += 3
        ranked.append({
            "score": score,
            "method": call.method,
            "url": call.url,
            "resource_type": call.resource_type,
            "status": call.status,
            "content_type": call.content_type,
            "post_data": call.post_data,
            "response_sample": sample[:CONTEXT_RESPONSE_LIMIT] if sample else None,
            "json_preview": _json_preview(sample) if sample else None,
        })
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return {
        "ranked_network_calls": ranked[:24],
        "discovered_api_hints": snapshot.discovered_apis[:80],
    }


def _extract_interaction_context(snapshot: SiteSnapshot) -> Dict[str, Any]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(snapshot.html or "", "html.parser")
    controls = []
    selector_query = (
        "input, textarea, select, button, a[href], [role=button], [aria-label], "
        "[class*=search], [id*=search], [class*=filter], [id*=filter]"
    )
    seen: set[str] = set()
    for tag in soup.select(selector_query)[:160]:
        text = _compact_text(tag.get_text(" ", strip=True), 180)
        attrs = {}
        for key in ["id", "class", "name", "type", "placeholder", "aria-label", "title", "role", "href", "value"]:
            val = tag.get(key)
            if not val:
                continue
            if isinstance(val, list):
                val = " ".join(str(v) for v in val[:6])
            attrs[key] = str(val)[:220]
        signature = f"{tag.name}:{attrs}:{text}"
        if signature in seen:
            continue
        seen.add(signature)
        selector = _selector_for_tag(tag)
        score = 0
        haystack = f"{selector} {text} {' '.join(attrs.values())}".lower()
        for word in ["search", "find", "query", "filter", "submit", "go"]:
            if word in haystack:
                score += 3
        if tag.name in {"input", "textarea", "select", "button"}:
            score += 1
        controls.append(
            {
                "selector_hint": selector,
                "tag": tag.name,
                "text": text,
                "attrs": attrs,
                "score": score,
                "html_sample": str(tag)[:700],
            }
        )
    controls.sort(key=lambda x: x["score"], reverse=True)
    return {
        "interactive_controls": controls[:40],
        "forms": [item.model_dump() for item in snapshot.forms[:20]],
        "has_search_like_control": any(c["score"] >= 3 for c in controls),
    }


class ParallelDiscoveryAgent:
    """Runs 4 lightweight scouts in parallel.

    Each scout reports a partial view (DOM/API/schema/risk) so the planner
    has more context than a single pass would give.
    """

    AGENT_IDS = ("dom_agent", "api_agent", "schema_agent", "risk_agent")

    async def run(
        self,
        snapshot: SiteSnapshot,
        goal: str,
        *,
        on_event: Optional[Any] = None,
    ) -> Dict[str, Any]:
        async def wrap(name: str, coro):
            if on_event:
                on_event("scout_start", {"id": name})
            try:
                result = await coro
                if on_event:
                    on_event("scout_done", {"id": name, "summary": _scout_summary(name, result)})
                return result
            except Exception as exc:
                if on_event:
                    on_event("scout_error", {"id": name, "error": str(exc)})
                return {"error": str(exc)}

        dom, api, schema, risk = await asyncio.gather(
            wrap("dom_agent", self._dom_agent(snapshot)),
            wrap("api_agent", self._api_agent(snapshot)),
            wrap("schema_agent", self._schema_agent(snapshot, goal)),
            wrap("risk_agent", self._risk_agent(snapshot)),
        )
        return {
            "dom_agent": dom,
            "api_agent": api,
            "schema_agent": schema,
            "risk_agent": risk,
        }

    async def _dom_agent(self, snapshot: SiteSnapshot) -> Dict[str, Any]:
        return {
            "title": snapshot.title,
            "html_chars": len(snapshot.html),
            "text_chars": len(snapshot.text_sample),
            "link_count": len(snapshot.links),
            "form_count": len(snapshot.forms),
            "script_count": len(snapshot.scripts),
            "strong_selectors": _guess_selectors(snapshot.html),
            "technology_hints": snapshot.technology_hints,
            "crawled_page_count": len(snapshot.crawled_pages),
            "php_like": any("PHP" in hint for hint in snapshot.technology_hints),
        }

    async def _api_agent(self, snapshot: SiteSnapshot) -> Dict[str, Any]:
        return {
            "network_call_count": len(snapshot.network_calls),
            "discovered_api_count": len(snapshot.discovered_apis),
            "top_api_hints": snapshot.discovered_apis[:20],
            "fetch_or_xhr": [call.model_dump() for call in snapshot.network_calls if call.resource_type in {"fetch", "xhr", "eventsource"}][:20],
            "calls_with_response_samples": [
                {
                    "url": call.url,
                    "method": call.method,
                    "status": call.status,
                    "content_type": call.content_type,
                    "sample": call.response_sample[:500] if call.response_sample else "",
                }
                for call in snapshot.network_calls
                if call.response_sample
            ][:10],
        }

    async def _schema_agent(self, snapshot: SiteSnapshot, goal: str) -> Dict[str, Any]:
        goal_lower = goal.lower()
        fields: List[str] = []
        for candidate in [
            "title", "price", "rating", "availability", "date", "author",
            "image", "link", "description", "email", "phone", "address",
            "sku", "stock", "category", "url", "name", "author",
        ]:
            if candidate in goal_lower:
                fields.append(candidate)
        return {
            "requested_field_hints": fields,
            "has_tables": "<table" in snapshot.html.lower(),
            "has_json_ld": "application/ld+json" in snapshot.html.lower(),
            "has_next_data": "__next_data__" in snapshot.html.lower(),
            "has_php_forms_or_links": any("PHP" in hint for hint in snapshot.technology_hints),
            "requested_output_format": detect_output_format(goal),
            "requested_page_intent": detect_page_intent(goal),
        }

    async def _risk_agent(self, snapshot: SiteSnapshot) -> Dict[str, Any]:
        risks = []
        if not snapshot.discovered_apis and not snapshot.network_calls:
            risks.append("No visible API calls captured; HTML parsing is the primary path.")
        if snapshot.forms:
            risks.append("Forms present; sessions/cookies may be needed for authenticated flows.")
        if len(snapshot.html) >= 300000:
            risks.append("HTML snapshot is large and may be truncated.")
        return {"risks": risks, "notes": snapshot.notes}


class InteractionPlannerAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def plan(
        self,
        snapshot: SiteSnapshot,
        goal: str,
        goal_memory: Dict[str, Any],
        *,
        max_steps: int = 8,
    ) -> InteractionPlan:
        if not self.llm.configured:
            return _fallback_interaction_plan(snapshot, goal, goal_memory, max_steps=max_steps)
        try:
            raw = await self.llm.chat_json(
                build_interaction_messages(snapshot, goal, goal_memory, max_steps),
                max_tokens=1800,
                agent="interaction",
            )
            return _coerce_interaction_plan(raw, goal, max_steps=max_steps)
        except Exception as exc:
            plan = _fallback_interaction_plan(snapshot, goal, goal_memory, max_steps=max_steps)
            plan.reason = f"Interaction planner LLM failed; using fallback: {type(exc).__name__}: {exc}"
            return plan


class EvaluationAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def evaluate(
        self,
        snapshot: SiteSnapshot,
        goal: str,
        plan: ExtractionPlan,
        run: ScriptRunResult,
    ) -> Dict[str, Any]:
        fallback = _heuristic_evaluation(run)
        if not self.llm.configured:
            return fallback
        try:
            raw = await self.llm.chat_json(build_evaluation_messages(snapshot, goal, plan, run), max_tokens=900, agent="evaluate")
            return {
                "passed": bool(raw.get("passed")),
                "score": float(raw.get("score") or 0),
                "missing": _as_str_list(raw.get("missing")),
                "problems": _as_str_list(raw.get("problems")),
                "next_fix": str(raw.get("next_fix") or ""),
            }
        except Exception as exc:
            fallback["problems"].append(f"Evaluator LLM failed: {type(exc).__name__}: {exc}")
            return fallback


def _scout_summary(name: str, result: Dict[str, Any]) -> str:
    if not isinstance(result, dict):
        return ""
    if name == "dom_agent":
        return f"{result.get('link_count', 0)} links · {result.get('form_count', 0)} forms · {len(result.get('strong_selectors', {}) or {})} strong selectors"
    if name == "api_agent":
        return f"{result.get('network_call_count', 0)} network calls · {result.get('discovered_api_count', 0)} api hints"
    if name == "schema_agent":
        return f"fields={result.get('requested_field_hints', [])} · fmt={result.get('requested_output_format', 'auto')}"
    if name == "risk_agent":
        risks = result.get("risks", []) or []
        return f"{len(risks)} risks flagged"
    return ""


class PlanningAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def plan(self, snapshot: SiteSnapshot, goal: str, sub_agent_report: Dict[str, Any] = None) -> ExtractionPlan:
        sub_agent_report = sub_agent_report or {}
        if not self.llm.configured:
            return _fallback_plan(snapshot, goal, "LLM is not configured.")

        try:
            raw = await self.llm.chat_json(build_plan_messages(snapshot, goal, sub_agent_report), max_tokens=1800, agent="planner")
            return _coerce_plan(raw, goal)
        except Exception as exc:
            return _fallback_plan(snapshot, goal, f"Planner LLM failed: {type(exc).__name__}: {exc}")


class CodeAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def generate(
        self,
        snapshot: SiteSnapshot,
        goal: str,
        plan: ExtractionPlan,
        sub_agent_report: Dict[str, Any] = None,
    ) -> GeneratedScript:
        sub_agent_report = sub_agent_report or {}
        if not self.llm.configured:
            return GeneratedScript(
                code=build_safe_fallback_script(goal),
                explanation="LLM is not configured; using deterministic fallback extractor.",
            )

        try:
            raw = await self.llm.chat_json(build_code_messages(snapshot, goal, plan, sub_agent_report), max_tokens=5000, agent="code")
            code = str(raw.get("code", "")).strip()
            if not code:
                raise ValueError("Generated script was empty.")
            return GeneratedScript(
                language=str(raw.get("language", "python")),
                code=code,
                explanation=str(raw.get("explanation", "")),
            )
        except Exception as exc:
            return GeneratedScript(
                code=build_safe_fallback_script(goal),
                explanation=f"Code-gen LLM failed; using fallback: {type(exc).__name__}: {exc}",
            )


class RepairAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def repair(
        self,
        snapshot: SiteSnapshot,
        goal: str,
        plan: ExtractionPlan,
        sub_agent_report: Dict[str, Any],
        script: GeneratedScript,
        run: ScriptRunResult,
    ) -> Optional[GeneratedScript]:
        if not self.llm.configured:
            return None
        try:
            messages = build_repair_messages(snapshot, goal, plan, sub_agent_report, script, run)
            raw = await self.llm.chat_json(messages, max_tokens=5000, agent="repair")
            code = str(raw.get("code", "")).strip()
            if not code:
                return None
            return GeneratedScript(
                language=str(raw.get("language", "python")),
                code=code,
                explanation=str(raw.get("explanation", "Repaired after failed execution.")),
            )
        except Exception:
            return None


class PresenterAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def present(
        self,
        snapshot: SiteSnapshot,
        goal: str,
        plan: ExtractionPlan,
        run: ScriptRunResult,
    ) -> str:
        if not self.llm.configured:
            return _fallback_answer(snapshot, goal, run)
        try:
            return await self.llm.chat_text(build_presenter_messages(snapshot, goal, plan, run), max_tokens=1200, agent="present")
        except Exception:
            return _fallback_answer(snapshot, goal, run)


def _snapshot_brief(snapshot: SiteSnapshot) -> Dict[str, Any]:
    return {
        "requested_url": snapshot.requested_url,
        "final_url": snapshot.final_url,
        "title": snapshot.title,
        "text_sample": snapshot.text_sample[:9000],
        "links": [item.model_dump() for item in snapshot.links[:80]],
        "scripts": snapshot.scripts[:50],
        "forms": [item.model_dump() for item in snapshot.forms[:25]],
        "network_calls": [item.model_dump() for item in snapshot.network_calls[:80]],
        "discovered_apis": snapshot.discovered_apis[:80],
        "technology_hints": snapshot.technology_hints,
        "notes": snapshot.notes,
        "dom_context": _extract_dom_context(snapshot, ""),
        "api_context": _extract_api_context(snapshot),
        "interaction_context": _extract_interaction_context(snapshot),
        "crawled_page_summaries": [
            {
                "url": p.url,
                "title": p.title,
                "status": p.status,
                "len": len(p.html),
                "text_sample": p.text_sample[:1800],
                "html_sample": p.html[:3500],
                "error": p.error,
            }
            for p in snapshot.crawled_pages[:30]
        ],
        "crawled_page_count": len(snapshot.crawled_pages),
        "goal_memory": snapshot.goal_memory,
        "interaction_plan": snapshot.interaction_plan.model_dump() if snapshot.interaction_plan else None,
        "interaction_trace": [item.model_dump() for item in snapshot.interaction_trace[:20]],
    }


def build_interaction_messages(
    snapshot: SiteSnapshot,
    goal: str,
    goal_memory: Dict[str, Any],
    max_steps: int,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the browser-interaction planner for a web extraction agent. "
                "Your job is to decide whether the page must be interacted with before data extraction. "
                "Use only this safe action DSL: search, click, fill, press, select, scroll, wait, snapshot. "
                "Never plan login, CAPTCHA bypass, payment, cart, checkout, account, admin, destructive, or write actions. "
                "Prefer one high-level search action when a search query is available because the executor can find search inputs/buttons. "
                "Respond only as valid JSON with keys: needs_interaction (boolean), confidence (0-1), search_query (string), "
                "expected_result (string), reason (string), actions (array). Each action object has keys: "
                "action, selector, role, text, value, key, wait_ms, reason. Keep actions short and robust."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "goal_memory": goal_memory,
                    "user_goal": goal,
                    "max_steps": max_steps,
                    "site": {
                        "url": snapshot.final_url,
                        "title": snapshot.title,
                        "text_sample": snapshot.text_sample[:2500],
                    },
                    "interaction_context": _extract_interaction_context(snapshot),
                    "forms": [item.model_dump() for item in snapshot.forms[:20]],
                    "api_context": _extract_api_context(snapshot),
                },
                ensure_ascii=False,
            ),
        },
    ]


def build_plan_messages(snapshot: SiteSnapshot, goal: str, sub_agent_report: Dict[str, Any]) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the planning agent of a universal web extraction system. "
                "Plan extractions from static HTML, JavaScript SPAs, PHP/server-rendered, WordPress, ASP.NET, JSON-LD, "
                "tables, forms, and visible network APIs. Be honest about login/CAPTCHA/paywall limits. "
                "ALWAYS respond with a single valid JSON object (no prose, no code fences) with exactly these keys: "
                "goal, strategy, target_fields (array of strings), likely_sources (array of strings), "
                "risks (array of strings), steps (array of strings), output_format (one of: csv, excel, html, table, json, markdown, auto)."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "user_goal": goal,
                    "site_snapshot": {**_snapshot_brief(snapshot), "dom_context": _extract_dom_context(snapshot, goal)},
                    "parallel_sub_agent_report": sub_agent_report,
                    "goal_memory": snapshot.goal_memory,
                    "requested_output_format_hint": detect_output_format(goal),
                    "requested_page_intent": detect_page_intent(goal),
                },
                ensure_ascii=False,
            ),
        },
    ]


def build_code_messages(
    snapshot: SiteSnapshot,
    goal: str,
    plan: ExtractionPlan,
    sub_agent_report: Dict[str, Any],
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the code-generation agent. Respond ONLY with a single valid JSON object containing keys: "
                "language ('python'), code (string), explanation (string). No prose, no code fences. "
                "The Python script must accept argv[1]=snapshot.json and argv[2]=output.json. "
                "snapshot.json contains: html, text_sample, links, forms, scripts, network_calls, discovered_apis, "
                "technology_hints, crawled_pages (list of {url, title, html, text_sample, status, error}), "
                "goal_memory, interaction_plan, and interaction_trace. "
                "Iterate snapshot['crawled_pages'] in addition to the primary html when present so multi-page goals work. "
                "Allowed libraries: sys, json, re, csv, io, html, time, bs4 (BeautifulSoup), httpx, urllib.parse, datetime, math, collections, playwright.sync_api. "
                "Allowed network behavior: safe GET/POST requests only to same-origin URLs or API endpoints explicitly present in snapshot.json; preserve hidden form fields and query params when needed. "
                "If interaction_plan is present, prefer parsing the post-interaction snapshot first; if that is insufficient, you may replay safe search/fill/click/press/scroll actions with Playwright. "
                "Forbidden: subprocess, os.system, shell=True, eval, exec, infinite loops, destructive writes, login bypass, CAPTCHA bypass, account changes. "
                "Prefer exact selectors from dom_context.candidate_elements and exact JSON paths from api_context.ranked_network_calls. "
                "If extraction cannot work, still write output.json with keys error, reason, evidence, and attempted_selectors_or_endpoints. "
                "Output to output.json a JSON object that BEST satisfies the requested output_format from the plan. "
                "Conventions: when the user asks for a table/CSV/Excel, produce {\"items\": [ {col: val, ...}, ... ]} "
                "or {\"columns\": [...], \"rows\": [[...], ...]}. When the user asks for HTML, produce a string under key 'html'. "
                "When the user asks for markdown, produce 'markdown'. When 'json'/'auto', produce a clean object."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "user_goal": goal,
                    "plan": plan.model_dump(),
                    "parallel_sub_agent_report": sub_agent_report,
                    "goal_memory": snapshot.goal_memory,
                    "site_snapshot": {**_snapshot_brief(snapshot), "dom_context": _extract_dom_context(snapshot, goal)},
                },
                ensure_ascii=False,
            ),
        },
    ]


def build_repair_messages(
    snapshot: SiteSnapshot,
    goal: str,
    plan: ExtractionPlan,
    sub_agent_report: Dict[str, Any],
    script: GeneratedScript,
    run: ScriptRunResult,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the repair agent for a generated web extraction script. Respond ONLY with one JSON object "
                "with keys language ('python'), code, explanation. Fix the script using the failure diagnostics. "
                "The script contract is unchanged: argv[1]=snapshot.json, argv[2]=output.json, write valid JSON. "
                "Use dom_context selector evidence and api_context response previews. If no data can be extracted, "
                "write output.json with error, reason, evidence, and attempted_selectors_or_endpoints. "
                "Do not use subprocess, os.system, eval, exec, shell=True, destructive writes, login bypass, or CAPTCHA bypass."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "user_goal": goal,
                    "plan": plan.model_dump(),
                    "parallel_sub_agent_report": sub_agent_report,
                    "goal_memory": snapshot.goal_memory,
                    "site_snapshot": {**_snapshot_brief(snapshot), "dom_context": _extract_dom_context(snapshot, goal)},
                    "previous_script": script.model_dump(),
                    "failed_run": run.model_dump(),
                },
                ensure_ascii=False,
            ),
        },
    ]


def build_presenter_messages(
    snapshot: SiteSnapshot,
    goal: str,
    plan: ExtractionPlan,
    run: ScriptRunResult,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the presenter. In plain language, summarize the extracted result, mention quality issues, "
                "and suggest the next action. Be concise (3-6 sentences)."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "goal": goal,
                    "site": snapshot.final_url,
                    "technology_hints": snapshot.technology_hints,
                    "goal_memory": snapshot.goal_memory,
                    "interaction_plan": snapshot.interaction_plan.model_dump() if snapshot.interaction_plan else None,
                    "interaction_trace": [item.model_dump() for item in snapshot.interaction_trace[:20]],
                    "plan": plan.model_dump(),
                    "run": run.model_dump(),
                    "crawled_page_count": len(snapshot.crawled_pages),
                },
                ensure_ascii=False,
            ),
        },
    ]


def build_evaluation_messages(
    snapshot: SiteSnapshot,
    goal: str,
    plan: ExtractionPlan,
    run: ScriptRunResult,
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are the extraction evaluator. Decide whether the run satisfies the user's goal. "
                "Respond only with valid JSON: passed (boolean), score (0-1), missing (array), problems (array), next_fix (string). "
                "Pass only when the output contains real extracted data or a clearly justified failure reason with evidence."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "goal": goal,
                    "goal_memory": snapshot.goal_memory,
                    "plan": plan.model_dump(),
                    "interaction_plan": snapshot.interaction_plan.model_dump() if snapshot.interaction_plan else None,
                    "interaction_trace": [item.model_dump() for item in snapshot.interaction_trace[:20]],
                    "run": run.model_dump(),
                },
                ensure_ascii=False,
            ),
        },
    ]


def _coerce_interaction_plan(raw: Dict[str, Any], goal: str, *, max_steps: int = 8) -> InteractionPlan:
    actions = []
    for item in raw.get("actions") or []:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "").lower().strip()
        if action not in {"search", "click", "fill", "press", "select", "scroll", "wait", "snapshot"}:
            continue
        actions.append(
            InteractionStep(
                action=action,
                selector=str(item.get("selector") or ""),
                role=str(item.get("role") or ""),
                text=str(item.get("text") or ""),
                value=str(item.get("value") or ""),
                key=str(item.get("key") or ""),
                wait_ms=int(item.get("wait_ms") or 0),
                reason=str(item.get("reason") or ""),
            )
        )
        if len(actions) >= max_steps:
            break
    search_query = str(raw.get("search_query") or infer_search_query(goal) or "")
    return InteractionPlan(
        needs_interaction=bool(raw.get("needs_interaction")) and bool(actions),
        confidence=float(raw.get("confidence") or 0),
        search_query=search_query,
        expected_result=str(raw.get("expected_result") or ""),
        actions=actions,
        reason=str(raw.get("reason") or ""),
    )


def _fallback_interaction_plan(
    snapshot: SiteSnapshot,
    goal: str,
    goal_memory: Dict[str, Any],
    *,
    max_steps: int = 8,
) -> InteractionPlan:
    query = str(goal_memory.get("query") or infer_search_query(goal) or "")
    needs = goal_likely_needs_interaction(goal, snapshot)
    actions: List[InteractionStep] = []
    if needs and query:
        actions = [
            InteractionStep(
                action="search",
                value=query,
                reason="Fallback autonomous search from the user's goal.",
            ),
            InteractionStep(action="wait", wait_ms=1200, reason="Wait for search results/network calls."),
            InteractionStep(action="scroll", value="900", wait_ms=800, reason="Trigger lazy-loaded results if present."),
            InteractionStep(action="snapshot", reason="Capture post-search DOM and network calls."),
        ][:max_steps]
    return InteractionPlan(
        needs_interaction=bool(actions),
        confidence=0.55 if actions else 0.0,
        search_query=query,
        expected_result="Search results or filtered content visible in the rendered page.",
        actions=actions,
        reason="Deterministic fallback based on search/filter cues.",
    )


def _heuristic_evaluation(run: ScriptRunResult) -> Dict[str, Any]:
    passed = bool(run.ok)
    score = 0.75 if passed else 0.2
    problems = []
    if not passed:
        data = run.data if isinstance(run.data, dict) else {}
        diagnostics = data.get("_diagnostics") if isinstance(data, dict) else None
        if isinstance(diagnostics, dict):
            problems.append(str(diagnostics.get("error_type") or diagnostics.get("reason") or "failed"))
        elif isinstance(data, dict) and data.get("reason"):
            problems.append(str(data.get("reason")))
        elif run.stderr:
            problems.append(run.stderr.splitlines()[-1])
        else:
            problems.append("Run failed or returned empty data.")
    return {
        "passed": passed,
        "score": score,
        "missing": [] if passed else ["usable extracted data"],
        "problems": problems,
        "next_fix": "" if passed else "Repair the generated script using diagnostics and post-interaction snapshot evidence.",
    }


def _as_str_list(v):
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str) and v:
        return [v]
    return []


def _coerce_plan(raw: Dict[str, Any], goal: str) -> ExtractionPlan:
    def _as_list(v):
        if isinstance(v, list):
            return [str(x) for x in v]
        if isinstance(v, str):
            return [v]
        return []

    return ExtractionPlan(
        goal=str(raw.get("goal") or goal),
        strategy=str(raw.get("strategy") or ""),
        target_fields=_as_list(raw.get("target_fields")),
        likely_sources=_as_list(raw.get("likely_sources")),
        risks=_as_list(raw.get("risks")),
        steps=_as_list(raw.get("steps")),
        output_format=str(raw.get("output_format") or detect_output_format(goal)),
    )


def _fallback_plan(snapshot: SiteSnapshot, goal: str, reason: str) -> ExtractionPlan:
    likely_sources = ["rendered HTML"]
    if snapshot.discovered_apis:
        likely_sources.append("visible API/network endpoints")
    if snapshot.forms:
        likely_sources.append("forms")
    if snapshot.technology_hints:
        likely_sources.extend(snapshot.technology_hints)
    if snapshot.crawled_pages:
        likely_sources.append(f"{len(snapshot.crawled_pages)} additional crawled pages")

    return ExtractionPlan(
        goal=goal,
        strategy=(
            "Use the rendered HTML, visible API hints, and any crawled pages. "
            "Extract headings, links, tables, text samples, forms, and discovered endpoints."
        ),
        target_fields=["title", "headings", "links", "tables", "discovered_apis", "text_sample"],
        likely_sources=likely_sources,
        risks=[f"{reason} Using deterministic fallback.", "Private backend source cannot be retrieved from public pages."],
        steps=[
            "Inspect rendered HTML and text on every captured page.",
            "Collect structured elements (headings, links, tables, forms).",
            "Surface discovered API hints for follow-up.",
            "Return JSON plus a natural-language summary.",
        ],
        output_format=detect_output_format(goal),
    )


def _fallback_answer(snapshot: SiteSnapshot, goal: str, run: ScriptRunResult) -> str:
    data = run.data if isinstance(run.data, dict) else {}
    headings = data.get("headings", [])[:5] if isinstance(data, dict) else []
    api_count = len(data.get("discovered_apis", [])) if isinstance(data, dict) else 0
    return (
        f"Analyzed {snapshot.final_url} for: {goal}. "
        f"Run ok={run.ok}. Crawled {len(snapshot.crawled_pages) + 1} page(s). "
        f"Found {api_count} possible API hints. "
        f"Top headings: {', '.join(item.get('text', '') for item in headings) or 'none'}."
    )


def _guess_selectors(html: str) -> Dict[str, int]:
    selectors = {
        "article": html.lower().count("<article"),
        "table": html.lower().count("<table"),
        "card_class": html.lower().count("card"),
        "product_class": html.lower().count("product"),
        "item_class": html.lower().count("item"),
        "list_class": html.lower().count("list"),
        "php_links": html.lower().count(".php"),
        "form": html.lower().count("<form"),
    }
    return {key: value for key, value in selectors.items() if value}
