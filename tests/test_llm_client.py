from __future__ import annotations

import json

import httpx
import pytest

from oge_bot.config import Settings
from oge_bot.llm.client import LLMClient, LLMError


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "deepseek_api_key": "",
        "openrouter_api_key": "",
        "llm_enabled": True,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_no_providers_raises() -> None:
    client = LLMClient(_settings())
    assert not client.available
    with pytest.raises(LLMError):
        await client.chat_json("sys", {"a": 1})


@pytest.mark.asyncio
async def test_provider_fallback_and_json_cleanup() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization", "")))
        if "api.deepseek.com" in str(request.url):
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(
            200,
            json={
                "model": "deepseek/deepseek-chat",
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"verdict":"correct","confidence":0.9,"reason":"ok"}\n```'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            },
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = _settings(deepseek_api_key="k1", openrouter_api_key="k2")
    try:
        result = await LLMClient(settings, http).chat_json("sys", {"student_answer": "x"})
    finally:
        await http.aclose()

    assert result.provider == "openrouter"
    assert result.content.startswith("{")
    assert json.loads(result.content)["verdict"] == "correct"
    assert result.tokens_in == 11
    assert result.tokens_out == 7
    assert len(seen) == 2
    assert seen[0][1] == "Bearer k1"
    assert seen[1][1] == "Bearer k2"


@pytest.mark.asyncio
async def test_all_providers_fail_gives_llm_error_without_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = _settings(deepseek_api_key="super-secret-key")
    try:
        with pytest.raises(LLMError) as exc_info:
            await LLMClient(settings, http).chat_json("sys", {"a": 1})
    finally:
        await http.aclose()
    assert "super-secret-key" not in str(exc_info.value)
    assert "HTTP 401" in str(exc_info.value)


@pytest.mark.asyncio
async def test_llm_disabled_does_not_call() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = _settings(deepseek_api_key="k", llm_enabled=False)
    try:
        client = LLMClient(settings, http)
        assert not client.available
        with pytest.raises(LLMError):
            await client.chat_json("sys", {"a": 1})
    finally:
        await http.aclose()
    assert calls == 0
