from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings


PROJECT_DIR = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_DIR / "runs"

load_dotenv(PROJECT_DIR / ".env")


class Settings(BaseSettings):
    # Generic LLM (any OpenAI-compatible provider, or Anthropic native)
    llm_provider: str = Field(default="deepseek", alias="LLM_PROVIDER")
    llm_model: str = Field(default="", alias="LLM_MODEL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="", alias="LLM_BASE_URL")

    # Back-compat DeepSeek envs (used when LLM_* aren't set)
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL")
    deepseek_model: str = Field(default="deepseek-chat", alias="DEEPSEEK_MODEL")

    request_timeout_seconds: int = Field(default=90, alias="REQUEST_TIMEOUT_SECONDS")
    script_timeout_seconds: int = Field(default=60, alias="SCRIPT_TIMEOUT_SECONDS")
    max_html_chars: int = Field(default=350000, alias="MAX_HTML_CHARS")
    max_text_chars: int = Field(default=18000, alias="MAX_TEXT_CHARS")

    crawl_max_pages: int = Field(default=50, alias="CRAWL_MAX_PAGES")
    crawl_max_concurrency: int = Field(default=4, alias="CRAWL_MAX_CONCURRENCY")
    max_interaction_steps: int = Field(default=8, alias="MAX_INTERACTION_STEPS")
    script_repair_attempts: int = Field(default=2, alias="SCRIPT_REPAIR_ATTEMPTS")


@lru_cache
def get_settings() -> Settings:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return Settings()
