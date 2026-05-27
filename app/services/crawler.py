import asyncio
import re
from typing import AsyncIterator, Callable, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.config import Settings
from app.models import CrawledPage, FormInfo, LinkInfo, NetworkCall, SiteSnapshot


API_HINT_RE = re.compile(
    r"""(?:(?:https?:)?//[^"'\s<>]*(?:/api/|/graphql|/v\d+/|/search|/query|/data|/products|/items)[^"'\s<>]*|/(?:api|graphql|v\d+|search|query|data|products|items)[^"'\s<>]*)""",
    re.IGNORECASE,
)


class StructureAgent:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def analyze(self, session_id: str, url: str, use_browser: bool = True) -> SiteSnapshot:
        if use_browser:
            try:
                return await self._analyze_with_browser(session_id, url)
            except Exception as exc:
                snapshot = await self._analyze_with_http(session_id, url)
                snapshot.notes.append(f"Browser analysis failed, fell back to HTTP fetch: {exc}")
                return snapshot
        return await self._analyze_with_http(session_id, url)

    # ---------- multi-page crawl ----------

    async def crawl(
        self,
        session_id: str,
        url: str,
        *,
        use_browser: bool = True,
        max_pages: int = 5,
        same_domain: bool = True,
        on_event: Optional[Callable[[str, dict], None]] = None,
    ) -> SiteSnapshot:
        """Build a snapshot for `url`, then crawl up to `max_pages-1` additional same-domain pages.

        Each additional page is fetched via plain HTTP (fast) and appended to
        snapshot.crawled_pages so the code agent can iterate them.
        """
        if max_pages <= 1:
            return await self.analyze(session_id, url, use_browser)

        max_pages = min(max_pages, self.settings.crawl_max_pages)
        primary = await self.analyze(session_id, url, use_browser)
        base_host = urlparse(primary.final_url).netloc

        visited: set[str] = {_norm(primary.final_url)}
        queue: List[str] = []
        for link in primary.links:
            if not link.href.startswith(("http://", "https://")):
                continue
            if same_domain and urlparse(link.href).netloc != base_host:
                continue
            n = _norm(link.href)
            if n in visited:
                continue
            queue.append(link.href)
            visited.add(n)
            if len(queue) >= max_pages * 3:
                break

        if on_event:
            on_event(
                "crawl_queue",
                {"queued": len(queue), "max_pages": max_pages, "host": base_host},
            )

        sem = asyncio.Semaphore(self.settings.crawl_max_concurrency)
        targets = queue[: max_pages - 1]

        async def fetch(idx: int, target: str) -> CrawledPage:
            async with sem:
                if on_event:
                    on_event("crawl_page_start", {"idx": idx, "url": target})
                try:
                    page = await self._fetch_page(target)
                    if on_event:
                        on_event(
                            "crawl_page_done",
                            {"idx": idx, "url": page.url, "status": page.status, "title": page.title},
                        )
                    return page
                except Exception as exc:
                    if on_event:
                        on_event("crawl_page_error", {"idx": idx, "url": target, "error": str(exc)})
                    return CrawledPage(url=target, html="", error=str(exc))

        pages = await asyncio.gather(*(fetch(i, t) for i, t in enumerate(targets, start=1)))
        primary.crawled_pages = pages
        return primary

    async def _fetch_page(self, url: str) -> CrawledPage:
        headers = {
            "User-Agent": "OpenExtractorAgent/0.2 (+local research tool)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        async with httpx.AsyncClient(follow_redirects=True, timeout=self.settings.request_timeout_seconds) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            html = response.text[: self.settings.max_html_chars]
            final_url = str(response.url)
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = (soup.title.string or "").strip() if soup.title else ""
        text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))[: self.settings.max_text_chars]
        return CrawledPage(url=final_url, title=title, html=html, text_sample=text, status=response.status_code)

    # ---------- single-page ----------

    async def _analyze_with_http(self, session_id: str, url: str) -> SiteSnapshot:
        page = await self._fetch_page(url)
        return self._build_snapshot(session_id, url, page.url, page.html, [])

    async def _analyze_with_browser(self, session_id: str, url: str) -> SiteSnapshot:
        from playwright.async_api import async_playwright

        network_calls: List[NetworkCall] = []
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent="OpenExtractorAgent/0.2 (+local research tool)",
                viewport={"width": 1366, "height": 900},
                service_workers="block",
            )
            page = await context.new_page()

            async def on_response(response):
                request = response.request
                if request.resource_type in {"xhr", "fetch", "document", "script", "eventsource"}:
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
            await page.goto(url, wait_until="networkidle", timeout=self.settings.request_timeout_seconds * 1000)
            html = (await page.content())[: self.settings.max_html_chars]
            final_url = page.url
            await browser.close()

        return self._build_snapshot(session_id, url, final_url, html, network_calls)

    def _build_snapshot(
        self,
        session_id: str,
        requested_url: str,
        final_url: str,
        html: str,
        network_calls: List[NetworkCall],
    ) -> SiteSnapshot:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        title = (soup.title.string or "").strip() if soup.title else ""
        text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))[: self.settings.max_text_chars]

        parsed_full = BeautifulSoup(html, "html.parser")
        links = self._extract_links(parsed_full, final_url)
        scripts = self._extract_scripts(parsed_full, final_url)
        forms = self._extract_forms(parsed_full, final_url)
        discovered_apis = self._discover_api_hints(html, final_url, network_calls)
        technology_hints = self._detect_technology_hints(html, final_url, forms, network_calls)

        notes = [
            "Server-side source code such as private PHP files cannot be fetched from a public URL.",
            "The snapshot contains delivered HTML, rendered DOM, script references, forms, and visible network/API calls.",
        ]

        return SiteSnapshot(
            session_id=session_id,
            requested_url=requested_url,
            final_url=final_url,
            title=title,
            html=html,
            text_sample=text,
            links=links[:120],
            scripts=scripts[:80],
            forms=forms[:30],
            network_calls=network_calls[:120],
            discovered_apis=discovered_apis[:120],
            technology_hints=technology_hints,
            notes=notes,
        )

    def _extract_links(self, soup: BeautifulSoup, base_url: str) -> List[LinkInfo]:
        links: List[LinkInfo] = []
        for tag in soup.select("a[href]"):
            href = urljoin(base_url, tag.get("href", ""))
            text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))[:120]
            if href:
                links.append(LinkInfo(text=text, href=href))
        return links

    def _extract_scripts(self, soup: BeautifulSoup, base_url: str) -> List[str]:
        scripts = []
        for tag in soup.select("script[src]"):
            src = urljoin(base_url, tag.get("src", ""))
            if src:
                scripts.append(src)
        return list(dict.fromkeys(scripts))

    def _extract_forms(self, soup: BeautifulSoup, base_url: str) -> List[FormInfo]:
        forms: List[FormInfo] = []
        for form in soup.select("form"):
            fields = []
            field_details = []
            for field in form.select("input[name], select[name], textarea[name]"):
                name = field.get("name", "")
                fields.append(name)
                field_details.append(
                    {
                        "name": name,
                        "tag": field.name or "",
                        "type": field.get("type", ""),
                        "value": field.get("value", "")[:200],
                    }
                )
            forms.append(
                FormInfo(
                    action=urljoin(base_url, form.get("action", "")),
                    method=(form.get("method") or "GET").upper(),
                    fields=[field for field in fields if field],
                    field_details=[field for field in field_details if field.get("name")],
                )
            )
        return forms

    def _discover_api_hints(self, html: str, base_url: str, network_calls: List[NetworkCall]) -> List[str]:
        hints = {call.url for call in network_calls if call.resource_type in {"xhr", "fetch"}}
        for match in API_HINT_RE.findall(html):
            hints.add(urljoin(base_url, match))
        return sorted(hints)

    def _detect_technology_hints(
        self,
        html: str,
        final_url: str,
        forms: List[FormInfo],
        network_calls: List[NetworkCall],
    ) -> List[str]:
        lower = html.lower()
        hints = set()
        candidates = [final_url] + [form.action for form in forms] + [call.url for call in network_calls]

        if any(".php" in item.lower() for item in candidates) or "phpsessid" in lower:
            hints.add("PHP/server-rendered page hints")
        if any(".aspx" in item.lower() for item in candidates) or "__viewstate" in lower:
            hints.add("ASP.NET/WebForms hints")
        if "wp-content" in lower or "wp-json" in lower:
            hints.add("WordPress hints")
        if "__next_data__" in lower:
            hints.add("Next.js embedded data")
        if "application/ld+json" in lower:
            hints.add("JSON-LD structured data")
        if forms:
            hints.add("HTML forms and hidden fields")

        return sorted(hints)


def _is_text_like(content_type: str) -> bool:
    value = content_type.lower()
    return any(kind in value for kind in ["json", "text", "xml", "javascript", "event-stream"])


def _norm(url: str) -> str:
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}{p.path.rstrip('/')}"
