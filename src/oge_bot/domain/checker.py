"""Детерминированная проверка коротких ответов."""

from __future__ import annotations

from dataclasses import dataclass

from oge_bot.domain.normalization import compact_key


@dataclass(frozen=True)
class CheckResult:
    verdict: str  # correct | incorrect | uncertain
    method: str  # deterministic | llm | none
    confidence: float
    reason: str | None = None
    matched_answer: str | None = None
    llm_call_id: int | None = None


def find_match(answer: str, accepted_answers: list[str]) -> str | None:
    """Возвращает совпавший эталонный вариант или None."""
    key = compact_key(answer)
    if not key:
        return None
    for accepted in accepted_answers:
        if compact_key(accepted) == key:
            return accepted
    return None


def check_deterministic(answer: str, accepted_answers: list[str]) -> CheckResult | None:
    """None означает «нет детерминированного решения, нужен fallback»."""
    if not compact_key(answer):
        return CheckResult(
            verdict="incorrect",
            method="deterministic",
            confidence=1.0,
            reason="Пустой ответ",
        )
    matched = find_match(answer, accepted_answers)
    if matched is not None:
        return CheckResult(
            verdict="correct",
            method="deterministic",
            confidence=1.0,
            matched_answer=matched,
        )
    return None
