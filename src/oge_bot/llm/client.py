"""Изолированный LLM-клиент (OpenAI-compatible: DeepSeek + OpenRouter fallback)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import httpx

from oge_bot.config import Settings


class LLMError(Exception):
    pass


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key: str
    model: str


@dataclass(frozen=True)
class LLMResult:
    content: str
    provider: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: int


def _strip_code_fences(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class LLMClient:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._http = http_client

    def providers(self) -> list[ProviderConfig]:
        result: list[ProviderConfig] = []
        s = self._settings
        if s.deepseek_api_key:
            result.append(
                ProviderConfig(
                    "deepseek",
                    s.deepseek_base_url.rstrip("/"),
                    s.deepseek_api_key,
                    s.deepseek_model,
                )
            )
        if s.openrouter_api_key:
            result.append(
                ProviderConfig(
                    "openrouter",
                    s.openrouter_base_url.rstrip("/"),
                    s.openrouter_api_key,
                    s.openrouter_model,
                )
            )
        return result

    @property
    def available(self) -> bool:
        return self._settings.llm_enabled and bool(self.providers())

    async def chat_json(self, system_prompt: str, payload: dict) -> LLMResult:
        providers = self.providers()
        if not self._settings.llm_enabled or not providers:
            raise LLMError("LLM отключена или не настроены ключи")

        user_content = json.dumps(payload, ensure_ascii=False)
        last_error = "неизвестная ошибка"
        client = self._http or httpx.AsyncClient()
        owns_client = self._http is None
        try:
            for provider in providers:
                started = time.perf_counter()
                try:
                    response = await client.post(
                        f"{provider.base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {provider.api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": provider.model,
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_content},
                            ],
                            "temperature": 0,
                            "max_tokens": self._settings.llm_max_output_tokens,
                            "response_format": {"type": "json_object"},
                            "stream": False,
                        },
                        timeout=self._settings.llm_timeout_seconds,
                    )
                    if response.status_code >= 400:
                        last_error = f"{provider.name}: HTTP {response.status_code}"
                        continue
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]
                    usage = data.get("usage") or {}
                    latency_ms = int((time.perf_counter() - started) * 1000)
                    return LLMResult(
                        content=_strip_code_fences(str(content)),
                        provider=provider.name,
                        model=str(data.get("model") or provider.model),
                        tokens_in=int(usage.get("prompt_tokens") or 0),
                        tokens_out=int(usage.get("completion_tokens") or 0),
                        latency_ms=latency_ms,
                    )
                except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                    last_error = f"{provider.name}: {type(exc).__name__}"
                    continue
        finally:
            if owns_client:
                await client.aclose()
        raise LLMError(last_error)
