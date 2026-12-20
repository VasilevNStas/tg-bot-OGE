"""Оркестрация проверки ответа: детерминированно → LLM-fallback → Attempt."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from oge_bot.db.models import Attempt, Question, User, utcnow
from oge_bot.domain.checker import CheckResult, check_deterministic
from oge_bot.domain.normalization import compact_key, trim_input
from oge_bot.llm.service import LlmService


async def ensure_user(
    session: AsyncSession,
    *,
    user_id: int,
    username: str | None,
    first_name: str | None,
) -> User:
    user = await session.get(User, user_id)
    now = utcnow()
    if user is None:
        user = User(
            id=user_id,
            username=username,
            first_name=first_name,
            created_at=now,
            last_seen_at=now,
        )
        session.add(user)
    else:
        user.username = username
        user.first_name = first_name
        user.last_seen_at = now
    await session.flush()
    return user


async def submit_answer(
    session: AsyncSession,
    llm: LlmService,
    *,
    user: User,
    question: Question,
    raw_answer: str,
) -> tuple[CheckResult, Attempt]:
    answer = trim_input(raw_answer, 300)
    accepted = list(question.accepted_answers or [])
    if question.correct_answer not in accepted:
        accepted.insert(0, question.correct_answer)

    result = check_deterministic(answer, accepted)
    if result is None:
        if llm.available:
            result = await llm.judge_answer(
                session, question=question, user_answer=answer, user_id=user.id
            )
        else:
            result = CheckResult(
                verdict="incorrect",
                method="deterministic",
                confidence=1.0,
                reason="Ответ не совпал с эталоном",
            )

    attempt = Attempt(
        user_id=user.id,
        question_id=question.id,
        answer_text=answer,
        normalized_answer=compact_key(answer),
        verdict=result.verdict,
        method=result.method,
        confidence=result.confidence,
        reason=result.reason,
        llm_call_id=result.llm_call_id,
    )
    session.add(attempt)
    await session.flush()
    return result, attempt
