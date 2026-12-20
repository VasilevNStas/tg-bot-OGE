from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from oge_bot.config import Settings
from oge_bot.db.base import session_scope
from oge_bot.db.models import Base
from oge_bot.llm.client import LLMError, LLMResult


class FakeLLMClient:
    def __init__(
        self,
        responses: list[Any] | None = None,
        *,
        available: bool = True,
        tokens_in: int = 100,
        tokens_out: int = 20,
    ) -> None:
        self.responses = list(responses or [])
        self.available = available
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._tokens_in = tokens_in
        self._tokens_out = tokens_out

    async def chat_json(self, system_prompt: str, payload: dict[str, Any]) -> LLMResult:
        self.calls.append((system_prompt, payload))
        if not self.responses:
            raise LLMError("нет заготовленного ответа")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        content = (
            response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)
        )
        return LLMResult(
            content=content,
            provider="fake",
            model="fake-model",
            tokens_in=self._tokens_in,
            tokens_out=self._tokens_out,
            latency_ms=1,
        )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        bot_token="",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        llm_enabled=True,
        llm_monthly_budget_usd=10.0,
        llm_daily_calls_per_user=30,
        llm_confidence_threshold=0.75,
        admin_username="admin",
        admin_password="secret",
        admin_session_secret="session-secret",
    )


@pytest.fixture
async def session_factory(
    settings: Settings,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.fixture
async def session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    async with session_scope(session_factory) as current:
        yield current
