import asyncio
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from app.models import ExtractionPlan, GeneratedScript, ScriptRunResult, SiteSnapshot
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
            raw = await self.llm.chat_json(build_plan_messages(snapshot, goal, sub_agent_report), max_tokens=1800)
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
            raw = await self.llm.chat_json(build_code_messages(snapshot, goal, plan, sub_agent_report), max_tokens=5000)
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
            raw = await self.llm.chat_json(messages, max_tokens=5000)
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
            return await self.llm.chat_text(build_presenter_messages(snapshot, goal, plan, run), max_tokens=1200)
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
    }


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
                "technology_hints, crawled_pages (list of {url, title, html, text_sample, status, error}). "
                "Iterate snapshot['crawled_pages'] in addition to the primary html when present so multi-page goals work. "
                "Allowed libraries: json, re, csv, io, html, bs4 (BeautifulSoup), httpx, urllib.parse, datetime, math, collections. "
                "Allowed network behavior: safe GET/POST requests only to same-origin URLs or API endpoints explicitly present in snapshot.json; preserve hidden form fields and query params when needed. "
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
                    "plan": plan.model_dump(),
                    "run": run.model_dump(),
                    "crawled_page_count": len(snapshot.crawled_pages),
                },
                ensure_ascii=False,
            ),
        },
    ]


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
