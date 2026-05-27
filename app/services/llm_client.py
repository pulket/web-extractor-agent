"""Multi-provider LLM client.

Supports OpenAI-compatible chat completions APIs (OpenAI, DeepSeek, xAI/Grok,
MiniMax, OpenRouter, any custom endpoint) plus Anthropic's native messages API.

Designed to be robust with weak models:
  * tries response_format=json_object when supported
  * falls back to plain text and extracts JSON
  * repairs slightly malformed JSON (code fences, trailing commas, leading
    "Here is the JSON:" prose) before giving up
  * retries once on parse failure with a stricter prompt
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

import httpx

from app.config import Settings


DEFAULT_MODELS: Dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-6",
    "deepseek": "deepseek-chat",
    "xai": "grok-2-latest",
    "minimax": "abab6.5s-chat",
    "openrouter": "openai/gpt-4o-mini",
}

DEFAULT_BASE_URLS: Dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "deepseek": "https://api.deepseek.com",
    "xai": "https://api.x.ai/v1",
    "minimax": "https://api.minimax.io/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


@dataclass
class LLMConfig:
    provider: str = "deepseek"
    model: str = "deepseek-chat"
    api_key: str = ""
    base_url: str = ""

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLMConfig":
        provider = (settings.llm_provider or "deepseek").lower()
        return cls(
            provider=provider,
            model=settings.llm_model or DEFAULT_MODELS.get(provider, "deepseek-chat"),
            api_key=settings.llm_api_key or settings.deepseek_api_key,
            base_url=settings.llm_base_url or DEFAULT_BASE_URLS.get(provider, settings.deepseek_base_url),
        )

    @classmethod
    def merge(cls, base: "LLMConfig", override: Optional[Dict[str, Any]]) -> "LLMConfig":
        if not override:
            return base
        provider = (override.get("provider") or "").strip().lower()
        if not provider or provider == "default":
            provider = base.provider
        api_key = (override.get("api_key") or "").strip() or base.api_key
        model = (override.get("model") or "").strip() or (
            base.model if provider == base.provider else DEFAULT_MODELS.get(provider, base.model)
        )
        base_url = (override.get("base_url") or "").strip() or (
            base.base_url if provider == base.provider else DEFAULT_BASE_URLS.get(provider, base.base_url)
        )
        return cls(provider=provider, model=model, api_key=api_key, base_url=base_url)


class LLMClient:
    def __init__(self, config: LLMConfig, *, timeout: int = 90):
        self.config = config
        self.timeout = timeout
        self.usage_callback: Optional[Callable[[Dict[str, Any]], None]] = None

    # ---------- public ----------

    @property
    def configured(self) -> bool:
        if not self.config.api_key:
            return False
        if "put-your" in self.config.api_key:
            return False
        return True

    @property
    def label(self) -> str:
        return f"{self.config.provider}:{self.config.model}"

    async def chat_text(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        agent: str = "llm",
    ) -> str:
        if not self.configured:
            raise RuntimeError("LLM is not configured (missing API key).")
        self._emit_estimated_usage(agent, "prompt", _estimate_message_tokens(messages))
        if self.config.provider == "anthropic":
            text = await self._anthropic_text(messages, temperature, max_tokens)
        else:
            text = await self._openai_text(messages, temperature, max_tokens, json_mode=False)
        self._emit_estimated_usage(agent, "completion", _estimate_text_tokens(text))
        return text

    async def chat_json(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 3500,
        agent: str = "llm",
    ) -> Dict[str, Any]:
        """Return JSON. Robust: tries json_object → repairs → retries with stricter system msg."""
        if not self.configured:
            raise RuntimeError("LLM is not configured (missing API key).")

        # First attempt — try native JSON mode when applicable
        self._emit_estimated_usage(agent, "prompt", _estimate_message_tokens(messages))
        raw = await self._chat_for_json(messages, temperature, max_tokens)
        self._emit_estimated_usage(agent, "completion", _estimate_text_tokens(raw))
        parsed = _try_parse_json(raw)
        if parsed is not None:
            return parsed

        # Second attempt — repair prompt: be even more explicit
        stricter = list(messages) + [
            {
                "role": "user",
                "content": (
                    "Your previous response was not valid JSON. Respond again with ONLY a single JSON object. "
                    "No code fences, no prose, no commentary. Just `{ ... }`."
                ),
            }
        ]
        self._emit_estimated_usage(agent, "prompt", _estimate_message_tokens(stricter))
        raw2 = await self._chat_for_json(stricter, max(0.0, temperature - 0.05), max_tokens)
        self._emit_estimated_usage(agent, "completion", _estimate_text_tokens(raw2))
        parsed2 = _try_parse_json(raw2)
        if parsed2 is not None:
            return parsed2

        raise ValueError(f"Model returned non-JSON output. First 200 chars: {raw[:200]!r}")

    async def stream_chat_content(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2000,
        response_format: Optional[Dict[str, str]] = None,
        agent: str = "llm",
    ) -> AsyncIterator[str]:
        if not self.configured:
            raise RuntimeError("LLM is not configured (missing API key).")
        self._emit_estimated_usage(agent, "prompt", _estimate_message_tokens(messages))
        if self.config.provider == "anthropic":
            async for chunk in self._anthropic_stream(messages, temperature, max_tokens):
                self._emit_estimated_usage(agent, "completion", _estimate_text_tokens(chunk))
                yield chunk
            return

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if response_format and self._supports_json_mode():
            payload["response_format"] = response_format

        headers = self._openai_headers()
        url = self.config.base_url.rstrip("/") + "/chat/completions"

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        self._emit_estimated_usage(agent, "completion", _estimate_text_tokens(content))
                        yield content

    def _emit_estimated_usage(self, agent: str, phase: str, tokens: int) -> None:
        if not self.usage_callback or tokens <= 0:
            return
        try:
            self.usage_callback(
                {
                    "agent": agent,
                    "phase": phase,
                    "tokens": tokens,
                    "estimated": True,
                    "provider": self.config.provider,
                    "model": self.config.model,
                }
            )
        except Exception:
            pass

    # ---------- internal ----------

    async def _chat_for_json(self, messages, temperature, max_tokens) -> str:
        if self.config.provider == "anthropic":
            # Anthropic doesn't expose response_format=json_object the same way; we ask in prompt.
            stricter = _ensure_json_system(messages)
            return await self._anthropic_text(stricter, temperature, max_tokens)

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = self._openai_headers()
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": _ensure_json_system(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self._supports_json_mode():
            payload["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]

    async def _openai_text(self, messages, temperature, max_tokens, json_mode: bool) -> str:
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        headers = self._openai_headers()
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode and self._supports_json_mode():
            payload["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]

    def _openai_headers(self) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        if self.config.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/local/extractor-agent"
            headers["X-Title"] = "Open Extractor Agent"
        return headers

    def _supports_json_mode(self) -> bool:
        # Most OpenAI-compatible APIs support this; MiniMax / some custom may not.
        if self.config.provider in {"openai", "deepseek", "openrouter", "xai"}:
            return True
        if self.config.provider in {"minimax"}:
            return False
        # custom: try it; if upstream rejects, the caller retries via repair path
        return True

    # ---------- Anthropic ----------

    async def _anthropic_text(self, messages, temperature, max_tokens) -> str:
        system, msgs = _split_anthropic_messages(messages)
        url = self.config.base_url.rstrip("/") + "/messages"
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": msgs,
        }
        if system:
            payload["system"] = system

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        # data["content"] is a list of blocks; join text blocks
        parts = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)

    async def _anthropic_stream(self, messages, temperature, max_tokens) -> AsyncIterator[str]:
        system, msgs = _split_anthropic_messages(messages)
        url = self.config.base_url.rstrip("/") + "/messages"
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": msgs,
            "stream": True,
        }
        if system:
            payload["system"] = system

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    try:
                        evt = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("type") == "content_block_delta":
                        delta = evt.get("delta") or {}
                        text = delta.get("text")
                        if text:
                            yield text


# ---------- helpers ----------

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    candidates = [text]

    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        candidates.append(fenced.group(1))

    # Find outermost JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        for attempt in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                value = json.loads(attempt)
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(value, dict):
                return value
    return None


def _ensure_json_system(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    out = list(messages)
    if not out or out[0].get("role") != "system":
        out.insert(0, {"role": "system", "content": "Respond with a single valid JSON object only. No prose."})
        return out
    sys = out[0]
    if "json" not in sys["content"].lower():
        out[0] = {**sys, "content": sys["content"].rstrip() + " Respond with a single valid JSON object only. No prose, no code fences."}
    return out


def _split_anthropic_messages(messages: List[Dict[str, str]]):
    system_parts = []
    msgs = []
    for m in messages:
        if m.get("role") == "system":
            system_parts.append(m.get("content", ""))
        else:
            msgs.append({"role": m.get("role", "user"), "content": m.get("content", "")})
    if not msgs:
        msgs = [{"role": "user", "content": ""}]
    return "\n\n".join(p for p in system_parts if p), msgs


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    # Cheap cross-provider approximation. English/code tends to sit around
    # 3-5 chars per token; use 4 so the UI updates without tokenizer deps.
    return max(1, math.ceil(len(text) / 4))


def _estimate_message_tokens(messages: List[Dict[str, str]]) -> int:
    total = 0
    for msg in messages:
        total += 4
        total += _estimate_text_tokens(str(msg.get("role", "")))
        total += _estimate_text_tokens(str(msg.get("content", "")))
    return total
