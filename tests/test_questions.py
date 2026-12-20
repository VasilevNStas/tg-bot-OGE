from __future__ import annotations

from oge_bot.db.models import Fact, FactSource, Source
from oge_bot.domain.questions import generate_questions


def test_generate_event_year_question() -> None:
    fact = Fact(
        code="f1",
        type="event",
        title="Отечественная война",
        aliases=["война 1812 года"],
        date_start=1812,
        summary="Краткое описание",
        status="verified",
    )
    fact.fact_sources = []
    questions = generate_questions(fact)
    assert len(questions) == 1
    question = questions[0]
    assert question.kind == "event_year"
    assert "Отечественная война" in question.prompt
    assert question.correct_answer == "1812"
    assert question.accepted_answers == ["1812", "война 1812 года"]


def test_generate_custom_question_with_aliases() -> None:
    fact = Fact(
        code="f2",
        type="term",
        title="эсеры",
        aliases=["ПСР", "ПСР"],
        short_answer="социалисты-революционеры",
        custom_question="Кто такие эсеры?",
        summary="Описание",
    )
    fact.fact_sources = []
    questions = generate_questions(fact)
    assert len(questions) == 1
    assert questions[0].kind == "custom"
    assert questions[0].prompt == "Кто такие эсеры?"
    assert questions[0].accepted_answers == ["социалисты-революционеры", "ПСР"]


def test_generate_short_answer_question() -> None:
    fact = Fact(
        code="f3",
        type="term",
        title="смерды",
        short_answer="свободные крестьяне-общинники",
        aliases=[],
        summary="Описание",
    )
    fact.fact_sources = []
    questions = generate_questions(fact)
    assert questions[0].kind == "short"
    assert questions[0].correct_answer == "свободные крестьяне-общинники"


def test_generate_no_questions_without_answer() -> None:
    fact = Fact(code="f4", type="term", title="без ответа", summary="x")
    fact.fact_sources = []
    assert generate_questions(fact) == []


def test_explanation_includes_only_verified_sources() -> None:
    fact = Fact(code="f5", type="event", title="Тест", date_start=1234, summary="Сводка")
    verified = Source(
        code="s1",
        title="Проверенный источник",
        url="https://example.org/source",
        status="verified",
    )
    draft = Source(
        code="s2",
        title="Черновик",
        url="https://example.org/draft",
        status="pending",
    )
    fact.fact_sources = [
        FactSource(source=verified, quote="цитата"),
        FactSource(source=draft, quote="черновик"),
    ]
    questions = generate_questions(fact)
    explanation = questions[0].explanation
    assert "Проверенный источник" in explanation
    assert "Черновик" not in explanation
    assert "https://example.org/source" in explanation
