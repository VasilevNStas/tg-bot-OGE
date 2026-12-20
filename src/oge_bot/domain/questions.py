"""Генерация вопросов из верифицированных фактов (детерминированно, без LLM)."""

from __future__ import annotations

from dataclasses import dataclass

from oge_bot.db.models import Fact


@dataclass(frozen=True)
class GeneratedQuestion:
    kind: str
    prompt: str
    correct_answer: str
    accepted_answers: list[str]
    explanation: str


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in values:
        value = raw.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _explanation_for(fact: Fact) -> str:
    parts = [fact.summary.strip()]
    if fact.details and fact.details.strip():
        parts.append(fact.details.strip())
    if fact.fact_sources:
        links = []
        for link in fact.fact_sources:
            source = link.source
            if source.status == "verified":
                links.append(f"{source.title}: {source.url}")
        if links:
            parts.append("Источники: " + "; ".join(links))
    return "\n\n".join(part for part in parts if part)


def generate_questions(fact: Fact) -> list[GeneratedQuestion]:
    """Возвращает вопросы, выводимые из факта. Эталон всегда берётся из факта."""
    explanation = _explanation_for(fact)
    aliases = list(fact.aliases or [])

    if fact.custom_question and fact.short_answer:
        accepted = _dedupe([fact.short_answer, *aliases])
        return [
            GeneratedQuestion(
                kind="custom",
                prompt=fact.custom_question.strip(),
                correct_answer=fact.short_answer.strip(),
                accepted_answers=accepted,
                explanation=explanation,
            )
        ]

    if fact.type in {"event", "date"} and fact.date_start:
        year = str(fact.date_start)
        accepted = _dedupe([year, *aliases])
        return [
            GeneratedQuestion(
                kind="event_year",
                prompt=f"В каком году произошло событие «{fact.title}»?",
                correct_answer=year,
                accepted_answers=accepted,
                explanation=explanation,
            )
        ]

    if fact.short_answer:
        accepted = _dedupe([fact.short_answer, *aliases])
        return [
            GeneratedQuestion(
                kind="short",
                prompt=f"Дайте краткий ответ: {fact.title}",
                correct_answer=fact.short_answer.strip(),
                accepted_answers=accepted,
                explanation=explanation,
            )
        ]

    return []
