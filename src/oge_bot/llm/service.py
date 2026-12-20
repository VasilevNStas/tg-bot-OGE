"""Сервисный слой LLM: судья коротких ответов и пояснения с проверкой цитат."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from oge_bot.config import Settings
from oge_bot.db.models import Fact, FactSource, LlmCall, Question, Source, VerdictCache
from oge_bot.domain.checker import CheckResult
from oge_bot.domain.normalization import answer_hash, trim_input
from oge_bot.llm.client import LLMError, LLMResult
from oge_bot.llm.schemas import (
    EXPLAIN_SYSTEM_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    ExplainResponse,
    JudgeResponse,
)


class LLMBackend(Protocol):
    @property
    def available(self) -> bool: ...

    async def chat_json(self, system_prompt: str, payload: dict) -> LLMResult: ...


@dataclass(frozen=True)
class ExplanationResult:
    answer: str
    sources: list[Source]
    llm_call_id: int | None = None


class LlmService:
    def __init__(self, settings: Settings, client: LLMBackend) -> None:
        self._settings = settings
        self._client = client

    @property
    def available(self) -> bool:
        return self._client.available

    def _cost_usd(self, tokens_in: int, tokens_out: int) -> float:
        price_in = self._settings.llm_price_input_per_mtok
        price_out = self._settings.llm_price_output_per_mtok
        return (tokens_in * price_in + tokens_out * price_out) / 1_000_000

    async def _month_spent_usd(self, session: AsyncSession) -> float:
        now = datetime.now(UTC)
        month_start = datetime(now.year, now.month, 1, tzinfo=UTC)
        value = await session.scalar(
            select(func.coalesce(func.sum(LlmCall.cost_usd), 0.0)).where(
                LlmCall.created_at >= month_start
            )
        )
        return float(value or 0.0)

    async def _daily_calls(self, session: AsyncSession, user_id: int) -> int:
        now = datetime.now(UTC)
        day_start = datetime(now.year, now.month, now.day, tzinfo=UTC)
        value = await session.scalar(
            select(func.count(LlmCall.id)).where(
                LlmCall.user_id == user_id, LlmCall.created_at >= day_start
            )
        )
        return int(value or 0)

    async def _within_limits(self, session: AsyncSession, user_id: int) -> bool:
        budget = self._settings.llm_monthly_budget_usd
        if budget <= 0:
            return False
        if await self._month_spent_usd(session) >= budget:
            return False
        if await self._daily_calls(session, user_id) >= self._settings.llm_daily_calls_per_user:
            return False
        return True

    async def _record_call(
        self,
        session: AsyncSession,
        *,
        user_id: int | None,
        purpose: str,
        provider: str = "",
        model: str = "",
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: int = 0,
        status: str = "ok",
        error: str | None = None,
    ) -> int:
        call = LlmCall(
            user_id=user_id,
            purpose=purpose,
            provider=provider,
            model=model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=self._cost_usd(tokens_in, tokens_out),
            latency_ms=latency_ms,
            status=status,
            error=error[:500] if error else None,
        )
        session.add(call)
        await session.flush()
        return call.id

    async def judge_answer(
        self,
        session: AsyncSession,
        *,
        question: Question,
        user_answer: str,
        user_id: int,
    ) -> CheckResult:
        if not self.available:
            return CheckResult(
                verdict="incorrect",
                method="deterministic",
                confidence=1.0,
                reason="Ответ не совпал с эталоном",
            )

        trimmed = trim_input(user_answer)
        digest = answer_hash(trimmed)
        cached = await session.scalar(
            select(VerdictCache).where(
                VerdictCache.question_id == question.id,
                VerdictCache.answer_hash == digest,
            )
        )
        if cached is not None:
            return CheckResult(
                verdict=cached.verdict,
                method="llm",
                confidence=cached.confidence,
                reason=cached.reason,
            )

        if not await self._within_limits(session, user_id):
            return CheckResult(
                verdict="uncertain",
                method="none",
                confidence=0.0,
                reason="Лимит обращений к LLM исчерпан",
            )

        payload = {
            "question": question.prompt,
            "reference_answer": question.correct_answer,
            "accepted_answers": list(question.accepted_answers or []),
            "student_answer": trimmed,
        }
        try:
            result = await self._client.chat_json(JUDGE_SYSTEM_PROMPT, payload)
        except LLMError as exc:
            call_id = await self._record_call(
                session,
                user_id=user_id,
                purpose="judge",
                status="error",
                error=str(exc),
            )
            return CheckResult(
                verdict="uncertain",
                method="none",
                confidence=0.0,
                reason="LLM недоступна",
                llm_call_id=call_id,
            )

        try:
            parsed = JudgeResponse.model_validate_json(result.content)
        except ValidationError:
            call_id = await self._record_call(
                session,
                user_id=user_id,
                purpose="judge",
                provider=result.provider,
                model=result.model,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                latency_ms=result.latency_ms,
                status="invalid",
                error="invalid judge schema",
            )
            return CheckResult(
                verdict="uncertain",
                method="none",
                confidence=0.0,
                reason="Некорректный ответ LLM",
                llm_call_id=call_id,
            )

        call_id = await self._record_call(
            session,
            user_id=user_id,
            purpose="judge",
            provider=result.provider,
            model=result.model,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            latency_ms=result.latency_ms,
            status="ok",
        )

        verdict = parsed.verdict
        confidence = parsed.confidence
        note: str | None = None
        if (
            verdict in {"correct", "incorrect"}
            and confidence < self._settings.llm_confidence_threshold
        ):
            verdict = "uncertain"
            note = "Недостаточная уверенность LLM"

        cached_row = VerdictCache(
            question_id=question.id,
            answer_hash=digest,
            verdict=verdict,
            confidence=confidence,
            reason=note or parsed.reason or None,
            model=result.model,
        )
        session.add(cached_row)
        await session.flush()

        return CheckResult(
            verdict=verdict,
            method="llm",
            confidence=confidence,
            reason=note or parsed.reason or None,
            llm_call_id=call_id,
        )

    async def explain(
        self,
        session: AsyncSession,
        *,
        fact: Fact,
        user_question: str,
        user_id: int,
    ) -> ExplanationResult | None:
        if not self.available:
            return None

        if fact.id is None:
            return None
        rows = await session.execute(
            select(FactSource, Source)
            .join(Source, Source.id == FactSource.source_id)
            .where(
                FactSource.fact_id == fact.id,
                Source.status == "verified",
            )
        )
        grounded: list[tuple[Source, str]] = []
        for link, source in rows.all():
            if link.quote and link.quote.strip():
                grounded.append((source, link.quote.strip()))
        if not grounded:
            return None

        if not await self._within_limits(session, user_id):
            return None

        allowed_ids = {source.id for source, _ in grounded}
        payload = {
            "fact": {
                "title": fact.title,
                "summary": fact.summary,
                "details": fact.details or "",
            },
            "sources": [
                {
                    "id": source.id,
                    "title": source.title,
                    "publisher": source.publisher or "",
                    "url": source.url,
                    "quote": quote,
                }
                for source, quote in grounded
            ],
            "student_question": trim_input(user_question, 300),
        }
        try:
            result = await self._client.chat_json(EXPLAIN_SYSTEM_PROMPT, payload)
        except LLMError as exc:
            await self._record_call(
                session,
                user_id=user_id,
                purpose="explain",
                status="error",
                error=str(exc),
            )
            return None

        try:
            parsed = ExplainResponse.model_validate_json(result.content)
        except ValidationError:
            await self._record_call(
                session,
                user_id=user_id,
                purpose="explain",
                provider=result.provider,
                model=result.model,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                latency_ms=result.latency_ms,
                status="invalid",
                error="invalid explain schema",
            )
            return None

        citations = set(parsed.citations)
        valid = (
            not parsed.insufficient
            and bool(parsed.answer.strip())
            and bool(citations)
            and citations <= allowed_ids
        )
        if not valid:
            await self._record_call(
                session,
                user_id=user_id,
                purpose="explain",
                provider=result.provider,
                model=result.model,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                latency_ms=result.latency_ms,
                status="invalid",
                error="invalid citations or insufficient answer",
            )
            return None

        call_id = await self._record_call(
            session,
            user_id=user_id,
            purpose="explain",
            provider=result.provider,
            model=result.model,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            latency_ms=result.latency_ms,
            status="ok",
        )
        used_sources: list[Source] = []
        seen: set[int] = set()
        for source, _ in grounded:
            if source.id in citations and source.id not in seen:
                seen.add(source.id)
                used_sources.append(source)
        return ExplanationResult(answer=parsed.answer, sources=used_sources, llm_call_id=call_id)
