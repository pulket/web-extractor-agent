from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, HttpUrl


class LLMOverride(BaseModel):
    provider: str = ""
    model: str = ""
    api_key: str = ""
    base_url: str = ""


class AnalyzeRequest(BaseModel):
    url: HttpUrl
    use_browser: bool = True


class PlanRequest(BaseModel):
    session_id: str
    extraction_goal: str = Field(min_length=3)


class ExtractRequest(BaseModel):
    session_id: str
    extraction_goal: str = Field(min_length=3)
    run_generated_code: bool = True


class RunRequest(BaseModel):
    run_id: str = ""
    url: HttpUrl
    extraction_goal: str = Field(min_length=3)
    use_browser: bool = True
    run_generated_code: bool = True
    max_pages: int = 1
    autonomous: bool = True
    max_interaction_steps: int = 8
    output_format: str = "auto"
    provider: str = ""
    model: str = ""
    api_key: str = ""
    base_url: str = ""


class LinkInfo(BaseModel):
    text: str
    href: str


class FormInfo(BaseModel):
    action: str
    method: str
    fields: List[str]
    field_details: List[Dict[str, str]] = Field(default_factory=list)


class NetworkCall(BaseModel):
    method: str
    url: str
    resource_type: str = ""
    status: Optional[int] = None
    content_type: str = ""
    post_data: Optional[str] = None
    response_sample: Optional[str] = None


class InteractionStep(BaseModel):
    action: str
    selector: str = ""
    role: str = ""
    text: str = ""
    value: str = ""
    key: str = ""
    wait_ms: int = 0
    reason: str = ""


class InteractionPlan(BaseModel):
    needs_interaction: bool = False
    confidence: float = 0.0
    search_query: str = ""
    expected_result: str = ""
    actions: List[InteractionStep] = Field(default_factory=list)
    reason: str = ""


class InteractionTrace(BaseModel):
    step: int
    action: str
    status: str
    detail: str = ""


class CrawledPage(BaseModel):
    url: str
    title: str = ""
    html: str
    text_sample: str = ""
    status: Optional[int] = None
    error: Optional[str] = None


class SiteSnapshot(BaseModel):
    session_id: str
    requested_url: str
    final_url: str
    title: str = ""
    html: str
    text_sample: str
    links: List[LinkInfo] = Field(default_factory=list)
    scripts: List[str] = Field(default_factory=list)
    forms: List[FormInfo] = Field(default_factory=list)
    network_calls: List[NetworkCall] = Field(default_factory=list)
    discovered_apis: List[str] = Field(default_factory=list)
    technology_hints: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)
    crawled_pages: List[CrawledPage] = Field(default_factory=list)
    goal_memory: Dict[str, Any] = Field(default_factory=dict)
    interaction_plan: Optional[InteractionPlan] = None
    interaction_trace: List[InteractionTrace] = Field(default_factory=list)


class ExtractionPlan(BaseModel):
    goal: str
    strategy: str
    target_fields: List[str]
    likely_sources: List[str]
    risks: List[str]
    steps: List[str]
    output_format: str = "auto"


class GeneratedScript(BaseModel):
    language: str = "python"
    code: str
    explanation: str


class ScriptRunResult(BaseModel):
    ok: bool
    stdout: str
    stderr: str
    data: Any = None


class ExtractResponse(BaseModel):
    plan: ExtractionPlan
    script: GeneratedScript
    run: Optional[ScriptRunResult]
    answer: str
    artifacts: Dict[str, Any] = Field(default_factory=dict)
