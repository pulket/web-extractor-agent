import json
import uuid
from typing import Any, AsyncIterator, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import PROJECT_DIR, get_settings
from app.models import (
    AnalyzeRequest,
    ExtractRequest,
    ExtractResponse,
    ExtractionPlan,
    GeneratedScript,
    PlanRequest,
    RunRequest,
    SiteSnapshot,
)
from app.services.agents import (
    CodeAgent,
    EvaluationAgent,
    InteractionPlannerAgent,
    ParallelDiscoveryAgent,
    PlanningAgent,
    PresenterAgent,
    RepairAgent,
    build_code_messages,
    build_goal_memory,
    build_plan_messages,
    build_presenter_messages,
    detect_output_format,
    detect_page_intent,
)
from app.services.crawler import StructureAgent
from app.services.interaction import BrowserActionExecutor
from app.services.llm_client import DEFAULT_BASE_URLS, DEFAULT_MODELS, LLMClient, LLMConfig
from app.services.script_runner import ExecutionAgent


settings = get_settings()
app = FastAPI(title="Open Extractor Agent", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = PROJECT_DIR / "app" / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

snapshots: Dict[str, SiteSnapshot] = {}
cancelled_runs: set[str] = set()


def _llm_from_request(req_override: Optional[Dict[str, Any]] = None) -> LLMClient:
    base = LLMConfig.from_settings(settings)
    cfg = LLMConfig.merge(base, req_override)
    return LLMClient(cfg, timeout=settings.request_timeout_seconds)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/build")
def build_journal():
    return FileResponse(STATIC_DIR / "build.html")


@app.get("/api/health")
def health():
    client = _llm_from_request(None)
    return {
        "ok": True,
        "llm_configured": client.configured,
        "provider": client.config.provider,
        "model": client.config.model,
        "default_models": DEFAULT_MODELS,
        "default_base_urls": DEFAULT_BASE_URLS,
    }


@app.post("/api/analyze", response_model=SiteSnapshot)
async def analyze(request: AnalyzeRequest):
    session_id = str(uuid.uuid4())
    agent = StructureAgent(settings)
    snapshot = await agent.analyze(session_id, str(request.url), request.use_browser)
    snapshots[session_id] = snapshot
    return snapshot


@app.post("/api/plan")
async def plan(request: PlanRequest):
    snapshot = snapshots.get(request.session_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail="Unknown session_id. Analyze a URL first.")
    llm = _llm_from_request(None)
    sub_agent_report = await ParallelDiscoveryAgent().run(snapshot, request.extraction_goal)
    return await PlanningAgent(llm).plan(snapshot, request.extraction_goal, sub_agent_report)


@app.post("/api/extract", response_model=ExtractResponse)
async def extract(request: ExtractRequest):
    snapshot = snapshots.get(request.session_id)
    if not snapshot:
        raise HTTPException(status_code=404, detail="Unknown session_id. Analyze a URL first.")

    llm = _llm_from_request(None)
    sub_agent_report = await ParallelDiscoveryAgent().run(snapshot, request.extraction_goal)
    plan_result = await PlanningAgent(llm).plan(snapshot, request.extraction_goal, sub_agent_report)
    script = await CodeAgent(llm).generate(snapshot, request.extraction_goal, plan_result, sub_agent_report)

    run = None
    if request.run_generated_code:
        run = ExecutionAgent(settings).run(script.code, snapshot)
        answer = await PresenterAgent(llm).present(snapshot, request.extraction_goal, plan_result, run)
    else:
        answer = "Generated an extraction plan and Python script. Code execution was skipped."

    return ExtractResponse(
        plan=plan_result,
        script=script,
        run=run,
        answer=answer,
        artifacts={"parallel_sub_agents": sub_agent_report},
    )


@app.post("/api/run/stream")
async def run_stream(request: RunRequest):
    return StreamingResponse(_run_stream_events(request), media_type="application/x-ndjson")


@app.post("/api/run/{run_id}/cancel")
def cancel_run(run_id: str):
    cancelled_runs.add(run_id)
    return {"ok": True, "run_id": run_id, "status": "cancel_requested"}


def _event(event: str, data: Any) -> str:
    return json.dumps({"event": event, "data": data}, ensure_ascii=False) + "\n"


class RunCancelled(Exception):
    pass


class TokenMeter:
    def __init__(self, provider: str, model: str):
        self.provider = provider
        self.model = model
        self.by_agent: Dict[str, Dict[str, Any]] = {}

    def record(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        agent = str(payload.get("agent") or "llm")
        phase = str(payload.get("phase") or "")
        tokens = max(0, int(payload.get("tokens") or 0))
        bucket = self.by_agent.setdefault(
            agent,
            {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated": bool(payload.get("estimated", True)),
            },
        )
        if phase == "prompt":
            bucket["prompt_tokens"] += tokens
        elif phase == "completion":
            bucket["completion_tokens"] += tokens
        bucket["total_tokens"] = bucket["prompt_tokens"] + bucket["completion_tokens"]
        bucket["estimated"] = bool(bucket.get("estimated", True) or payload.get("estimated", True))
        return self.snapshot()

    def snapshot(self) -> Dict[str, Any]:
        prompt = sum(int(v.get("prompt_tokens") or 0) for v in self.by_agent.values())
        completion = sum(int(v.get("completion_tokens") or 0) for v in self.by_agent.values())
        return {
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "estimated": True,
            "by_agent": self.by_agent,
        }


async def _run_stream_events(request: RunRequest) -> AsyncIterator[str]:
    override = {
        "provider": request.provider,
        "model": request.model,
        "api_key": request.api_key,
        "base_url": request.base_url,
    }
    llm = _llm_from_request(override)
    session_id = (request.run_id or "").strip() or str(uuid.uuid4())
    cancelled_runs.discard(session_id)

    requested_format = (
        request.output_format if request.output_format and request.output_format != "auto" else detect_output_format(request.extraction_goal)
    )
    page_intent = detect_page_intent(request.extraction_goal)
    max_pages = max(request.max_pages, page_intent or 1)

    # ---------- helpers ----------
    events_buffer: list[str] = []
    token_meter = TokenMeter(llm.config.provider, llm.config.model)

    def emit(name: str, payload: Any):
        events_buffer.append(_event(name, payload))

    def on_llm_usage(payload: Dict[str, Any]):
        emit("token_usage", token_meter.record(payload))

    llm.usage_callback = on_llm_usage

    def is_cancelled() -> bool:
        return session_id in cancelled_runs

    def check_cancelled():
        if is_cancelled():
            raise RunCancelled()

    def think(title: str, detail: str = "", kind: str = "info"):
        # The user-facing UI no longer narrates agent reasoning. Kept as a no-op
        # so the orchestrator below stays readable; if needed for debugging,
        # uncomment the emit() below.
        # emit("thinking", {"title": title, "detail": detail, "kind": kind})
        return

    def node(node_id: str, label: str, *, kind: str = "agent", detail: str = "", col: int = 0, parents=None, status: str = "pending"):
        emit(
            "flow_node",
            {
                "id": node_id,
                "label": label,
                "kind": kind,
                "detail": detail,
                "col": col,
                "parents": parents or [],
                "status": status,
            },
        )

    def status(node_id: str, st: str, detail: str = ""):
        emit("flow_status", {"id": node_id, "status": st, "detail": detail})

    async def drain():
        while events_buffer:
            yield events_buffer.pop(0)

    # ---------- run ----------
    try:
        emit("run_started", {"run_id": session_id})
        emit("token_usage", token_meter.snapshot())
        # Header thought
        think(
            f"Run starting with {llm.config.provider}:{llm.config.model}",
            detail=f"goal: {request.extraction_goal[:160]} · max_pages={max_pages} · output={requested_format}",
        )

        # Stage 1: Structure
        node("structure", "Structure Agent", kind="crawl", detail=f"loading {request.url}", col=0, status="active")
        think("Loading the page", f"Fetching {request.url} with {'browser' if request.use_browser else 'http'} renderer.")
        async for ev in drain():
            yield ev
        check_cancelled()

        crawler = StructureAgent(settings)
        crawl_events: list[tuple[str, dict]] = []

        def on_crawl(name, data):
            crawl_events.append((name, data))

        if max_pages > 1:
            snapshot = await crawler.crawl(
                session_id,
                str(request.url),
                use_browser=request.use_browser,
                max_pages=max_pages,
                on_event=on_crawl,
            )
        else:
            snapshot = await crawler.analyze(session_id, str(request.url), request.use_browser)

        goal_memory = build_goal_memory(
            request.extraction_goal,
            snapshot,
            output_format=requested_format,
            max_pages=max_pages,
        )
        snapshot.goal_memory = goal_memory
        snapshots[session_id] = snapshot

        status(
            "structure",
            "done",
            detail=f"{snapshot.title[:40] or 'untitled'} · {len(snapshot.links)} links",
        )
        emit(
            "snapshot",
            {
                "session_id": session_id,
                "final_url": snapshot.final_url,
                "title": snapshot.title,
                "links": len(snapshot.links),
                "forms": len(snapshot.forms),
                "network_calls": len(snapshot.network_calls),
                "apis": len(snapshot.discovered_apis),
                "technology_hints": snapshot.technology_hints,
                "crawled_pages": len(snapshot.crawled_pages),
            },
        )
        think(
            "Page captured",
            f"{snapshot.final_url} · {len(snapshot.links)} links · {len(snapshot.forms)} forms · "
            f"{len(snapshot.network_calls)} network calls · {len(snapshot.discovered_apis)} api hints"
            + (f" · tech: {', '.join(snapshot.technology_hints)}" if snapshot.technology_hints else ""),
            kind="result",
        )

        # Multi-page crawl nodes (dynamic — added based on user's need)
        if max_pages > 1:
            queue_evt = next((d for n, d in crawl_events if n == "crawl_queue"), None)
            if queue_evt:
                think(
                    f"Multi-page crawl planned",
                    f"queue={queue_evt['queued']} · host={queue_evt['host']} · cap={queue_evt['max_pages']}",
                )
            # Add a single "crawl" parent node to keep the diagram readable, with per-page status detail
            page_count = len(snapshot.crawled_pages)
            node(
                "crawl",
                "Multi-page crawl",
                kind="crawl",
                detail=f"{page_count} extra pages",
                col=0,
                parents=["structure"],
                status="active",
            )
            for name, data in crawl_events:
                if name == "crawl_page_done":
                    think(
                        f"Fetched page {data['idx']}: {data.get('title') or data['url']}",
                        f"status={data.get('status')}",
                    )
                elif name == "crawl_page_error":
                    think(
                        f"Page {data['idx']} failed",
                        f"{data['url']} — {data['error']}",
                        kind="warn",
                    )
            ok_count = sum(1 for p in snapshot.crawled_pages if not p.error)
            status("crawl", "done", detail=f"{ok_count}/{page_count} ok")
        async for ev in drain():
            yield ev
        check_cancelled()

        # Stage 1.5: Goal memory + autonomous browser interaction
        node(
            "goal_memory",
            "Goal Memory",
            kind="memory",
            detail=("interaction likely" if goal_memory.get("likely_needs_interaction") else "DOM/API likely"),
            col=1,
            parents=["crawl" if max_pages > 1 else "structure"],
            status="done",
        )
        emit("goal_memory", goal_memory)

        if request.autonomous and request.use_browser:
            node("interaction_plan", "Interaction Planner", kind="reason", col=2, parents=["goal_memory"], status="active")
            async for ev in drain():
                yield ev
            check_cancelled()

            interaction_plan = await InteractionPlannerAgent(llm).plan(
                snapshot,
                request.extraction_goal,
                goal_memory,
                max_steps=min(max(1, request.max_interaction_steps), settings.max_interaction_steps),
            )
            emit("interaction_plan", interaction_plan.model_dump())
            status(
                "interaction_plan",
                "done",
                detail=(
                    f"{len(interaction_plan.actions)} action(s)"
                    if interaction_plan.needs_interaction
                    else "no interaction needed"
                ),
            )

            if interaction_plan.needs_interaction and interaction_plan.actions:
                node("interaction", "Browser Interaction", kind="browser", col=3, parents=["interaction_plan"], status="active")
                interaction_events: list[tuple[str, dict]] = []

                def on_interaction(name, data):
                    interaction_events.append((name, data))
                    if name == "interaction_step":
                        emit(
                            "run_log",
                            {
                                "message": (
                                    f"interaction step {data.get('step')}: "
                                    f"{data.get('action')} -> {data.get('status')}"
                                )
                            },
                        )

                async for ev in drain():
                    yield ev
                check_cancelled()

                post_snapshot = await BrowserActionExecutor(settings).run(
                    session_id,
                    str(request.url),
                    request.extraction_goal,
                    interaction_plan,
                    max_steps=min(max(1, request.max_interaction_steps), settings.max_interaction_steps),
                    on_event=on_interaction,
                )
                post_snapshot.goal_memory = {
                    **goal_memory,
                    "progress": goal_memory.get("progress", []) + ["Autonomous browser interaction completed."],
                }
                post_snapshot.crawled_pages = snapshot.crawled_pages
                post_snapshot.notes = list(dict.fromkeys(snapshot.notes + post_snapshot.notes))
                snapshot = post_snapshot
                snapshots[session_id] = snapshot
                done_steps = sum(1 for item in snapshot.interaction_trace if item.status == "done")
                status(
                    "interaction",
                    "done" if done_steps else "error",
                    detail=f"{done_steps}/{len(interaction_plan.actions)} steps completed",
                )
                emit(
                    "snapshot",
                    {
                        "session_id": session_id,
                        "final_url": snapshot.final_url,
                        "title": snapshot.title,
                        "links": len(snapshot.links),
                        "forms": len(snapshot.forms),
                        "network_calls": len(snapshot.network_calls),
                        "apis": len(snapshot.discovered_apis),
                        "technology_hints": snapshot.technology_hints,
                        "crawled_pages": len(snapshot.crawled_pages),
                        "interaction_steps": len(snapshot.interaction_trace),
                    },
                )
            else:
                node("interaction", "Browser Interaction", kind="browser", col=3, parents=["interaction_plan"], status="done", detail="skipped")
        else:
            emit("run_log", {"message": "Autonomous browser interaction disabled for this run."})

        async for ev in drain():
            yield ev
        check_cancelled()

        # Stage 2: Parallel scouts
        scout_parent = "interaction" if request.autonomous and request.use_browser else "goal_memory"
        for sid, label in [
            ("dom_agent", "DOM scout"),
            ("api_agent", "API scout"),
            ("schema_agent", "Schema scout"),
            ("risk_agent", "Risk scout"),
        ]:
            node(sid, label, kind="scout", col=4, parents=[scout_parent], status="active")
        think("4 scouts running in parallel", "DOM, API, schema, and risk — concurrent inspection.")
        async for ev in drain():
            yield ev
        check_cancelled()

        scout_events: list[tuple[str, dict]] = []

        def on_scout(name, data):
            scout_events.append((name, data))

        sub_agent_report = await ParallelDiscoveryAgent().run(snapshot, request.extraction_goal, on_event=on_scout)
        check_cancelled()
        for name, data in scout_events:
            sid = data.get("id")
            if name == "scout_done":
                status(sid, "done", detail=data.get("summary", ""))
                think(f"{sid} done", data.get("summary", ""), kind="result")
            elif name == "scout_error":
                status(sid, "error", detail=data.get("error", ""))
                think(f"{sid} failed", data.get("error", ""), kind="warn")
        emit("sub_agents", sub_agent_report)
        async for ev in drain():
            yield ev
        check_cancelled()

        # Stage 3: Planner
        node("planner", "Planner", kind="reason", col=5, parents=list(ParallelDiscoveryAgent.AGENT_IDS), status="active")
        think("Planning extraction strategy", f"Synthesizing scout reports into a plan with {llm.label}.")
        async for ev in drain():
            yield ev

        plan_result = await _stream_plan(llm, snapshot, request.extraction_goal, sub_agent_report, events_buffer, is_cancelled)
        check_cancelled()
        if not plan_result:
            plan_result = await PlanningAgent(llm).plan(snapshot, request.extraction_goal, sub_agent_report)
        check_cancelled()

        emit("plan", plan_result.model_dump())
        status("planner", "done", detail=f"format={plan_result.output_format} · {len(plan_result.steps)} steps")
        think(
            "Plan ready",
            f"format={plan_result.output_format} · {len(plan_result.target_fields)} fields · {len(plan_result.steps)} steps",
            kind="result",
        )
        async for ev in drain():
            yield ev
        check_cancelled()

        # Stage 4: Code agent
        node("code", "Code Agent", kind="reason", col=6, parents=["planner"], status="active")
        think("Writing custom Python extractor", "The code agent generates a one-off script tailored to this site.")
        async for ev in drain():
            yield ev

        script = await _stream_code(llm, snapshot, request.extraction_goal, plan_result, sub_agent_report, events_buffer, is_cancelled)
        check_cancelled()
        if not script:
            script = await CodeAgent(llm).generate(snapshot, request.extraction_goal, plan_result, sub_agent_report)
        check_cancelled()

        emit("script", script.model_dump())
        status("code", "done", detail=f"{len(script.code.splitlines())} lines")
        think("Script ready", script.explanation[:160] if script.explanation else f"{len(script.code.splitlines())} lines", kind="result")
        async for ev in drain():
            yield ev
        check_cancelled()

        # Stage 5: Execute
        run = None
        evaluation = None
        if request.run_generated_code:
            node("execute", "Execution", kind="exec", col=7, parents=["code"], status="active")
            think("Executing extractor locally", f"timeout={settings.script_timeout_seconds}s")
            async for ev in drain():
                yield ev
            check_cancelled()
            run = ExecutionAgent(settings).run(script.code, snapshot, is_cancelled=is_cancelled)
            emit("run", run.model_dump())
            check_cancelled()

            node("evaluate", "Evaluator", kind="reason", col=8, parents=["execute"], status="active")
            evaluation = await EvaluationAgent(llm).evaluate(snapshot, request.extraction_goal, plan_result, run)
            emit("evaluation", evaluation)
            check_cancelled()

            repair_attempts = 0
            while (
                not evaluation.get("passed")
                and llm.configured
                and repair_attempts < max(0, settings.script_repair_attempts)
            ):
                repair_attempts += 1
                emit(
                    "run_log",
                    {
                        "message": (
                            f"Evaluator score={evaluation.get('score')}. "
                            f"Repair attempt {repair_attempts}/{settings.script_repair_attempts}: "
                            f"{evaluation.get('next_fix') or 'improve extraction'}"
                        )
                    },
                )
                repaired = await RepairAgent(llm).repair(snapshot, request.extraction_goal, plan_result, sub_agent_report, script, run)
                check_cancelled()
                if not repaired:
                    emit("run_log", {"message": "Repair agent could not produce a valid repaired script."})
                    break
                script = repaired
                emit("script", {**script.model_dump(), "repair_attempt": repair_attempts})
                run = ExecutionAgent(settings).run(script.code, snapshot, is_cancelled=is_cancelled)
                emit("run", {**run.model_dump(), "repair_attempt": repair_attempts})
                check_cancelled()
                evaluation = await EvaluationAgent(llm).evaluate(snapshot, request.extraction_goal, plan_result, run)
                emit("evaluation", {**evaluation, "repair_attempt": repair_attempts})
                check_cancelled()

            status("evaluate", "done" if evaluation.get("passed") else "error", detail=f"score={evaluation.get('score')}")
            status(
                "execute",
                "done" if run.ok and evaluation.get("passed") else "error",
                detail=("ok" if run.ok and evaluation.get("passed") else _run_failure_summary(run)),
            )
            think(
                "Execution finished",
                f"ok={run.ok} · stdout={len(run.stdout)}B · stderr={len(run.stderr)}B",
                kind="result" if run.ok else "warn",
            )
            # Emit the structured output for the dynamic renderer
            emit("output", {"format": plan_result.output_format or requested_format, "data": run.data})
        else:
            think("Execution skipped", "Code generated but not executed.", kind="warn")
        async for ev in drain():
            yield ev
        check_cancelled()

        # Stage 6: Presenter
        node("present", "Presenter", kind="reason", col=9, parents=["evaluate"] if run else ["code"], status="active")
        think("Writing the final answer", "Summarizing the result in plain language.")
        async for ev in drain():
            yield ev

        answer = ""
        if run and llm.configured:
            try:
                chunks: list[str] = []
                async for chunk in llm.stream_chat_content(
                    build_presenter_messages(snapshot, request.extraction_goal, plan_result, run),
                    temperature=0.2,
                    max_tokens=1200,
                    agent="present",
                ):
                    check_cancelled()
                    chunks.append(chunk)
                    emit("answer_chunk", {"text": chunk})
                    async for ev in drain():
                        yield ev
                answer = "".join(chunks)
            except Exception as exc:
                emit("run_log", {"message": f"Presenter streaming failed; falling back: {type(exc).__name__}: {exc}"})
                answer = await PresenterAgent(llm).present(snapshot, request.extraction_goal, plan_result, run)
                emit("answer_chunk", {"text": answer})
        elif run:
            answer = await PresenterAgent(llm).present(snapshot, request.extraction_goal, plan_result, run)
            emit("answer_chunk", {"text": answer})
        else:
            answer = "Generated an extraction plan and Python script. Execution was skipped."
            emit("answer_chunk", {"text": answer})

        emit("answer", {"text": answer})
        status("present", "done", detail="done")
        think("Done", "Run complete.", kind="result")
        emit("done", {"ok": True})
        async for ev in drain():
            yield ev

    except RunCancelled:
        emit("cancelled", {"run_id": session_id, "message": "Run stopped by user."})
        emit("done", {"ok": False, "cancelled": True})
        async for ev in drain():
            yield ev
    except Exception as exc:
        emit("error", {"message": f"{type(exc).__name__}: {exc}"})
        async for ev in drain():
            yield ev
    finally:
        cancelled_runs.discard(session_id)
        llm.usage_callback = None


def _run_failure_summary(run) -> str:
    data = run.data if isinstance(run.data, dict) else {}
    diag = data.get("_diagnostics") if isinstance(data, dict) else None
    if isinstance(diag, dict):
        return str(diag.get("error_type") or diag.get("reason") or "failed")[:80]
    if isinstance(data, dict) and data.get("reason"):
        return str(data.get("reason"))[:80]
    if run.stderr:
        return run.stderr.splitlines()[-1][:80]
    return "failed or empty extraction"


async def _stream_plan(
    llm: LLMClient,
    snapshot: SiteSnapshot,
    goal: str,
    sub_agent_report: Dict[str, Any],
    events_buffer: list[str],
    is_cancelled=None,
) -> Optional[ExtractionPlan]:
    if not llm.configured:
        return None
    try:
        chunks: list[str] = []
        events_buffer.append(_event("llm_start", {"agent": "planner", "message": f"Planner streaming via {llm.label}."}))
        messages = build_plan_messages(snapshot, goal, sub_agent_report)
        async for chunk in llm.stream_chat_content(
            messages,
            temperature=0.1,
            max_tokens=1800,
            response_format={"type": "json_object"},
            agent="planner",
        ):
            if is_cancelled and is_cancelled():
                return None
            chunks.append(chunk)
            events_buffer.append(_event("llm_chunk", {"agent": "planner", "text": chunk}))
        raw_text = "".join(chunks)
        from app.services.llm_client import _try_parse_json  # type: ignore

        parsed = _try_parse_json(raw_text)
        if parsed is None:
            return None
        from app.services.agents import _coerce_plan  # type: ignore

        return _coerce_plan(parsed, goal)
    except Exception as exc:
        events_buffer.append(_event("run_log", {"message": f"Planner streaming failed: {exc}"}))
        return None


async def _stream_code(
    llm: LLMClient,
    snapshot: SiteSnapshot,
    goal: str,
    plan_result: ExtractionPlan,
    sub_agent_report: Dict[str, Any],
    events_buffer: list[str],
    is_cancelled=None,
) -> Optional[GeneratedScript]:
    if not llm.configured:
        return None
    try:
        chunks: list[str] = []
        events_buffer.append(_event("llm_start", {"agent": "code", "message": f"Code agent streaming via {llm.label}."}))
        messages = build_code_messages(snapshot, goal, plan_result, sub_agent_report)
        async for chunk in llm.stream_chat_content(
            messages,
            temperature=0.1,
            max_tokens=5000,
            response_format={"type": "json_object"},
            agent="code",
        ):
            if is_cancelled and is_cancelled():
                return None
            chunks.append(chunk)
            events_buffer.append(_event("llm_chunk", {"agent": "code", "text": chunk}))
        raw_text = "".join(chunks)
        from app.services.llm_client import _try_parse_json  # type: ignore

        parsed = _try_parse_json(raw_text)
        if not parsed:
            return None
        code = str(parsed.get("code", "")).strip()
        if not code:
            return None
        return GeneratedScript(
            language=str(parsed.get("language", "python")),
            code=code,
            explanation=str(parsed.get("explanation", "")),
        )
    except Exception as exc:
        events_buffer.append(_event("run_log", {"message": f"Code streaming failed: {exc}"}))
        return None
