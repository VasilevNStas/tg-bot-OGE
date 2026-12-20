"""Импорт источников, тем и фактов из JSON + детерминированная генерация вопросов."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from oge_bot.config import get_settings
from oge_bot.db.base import create_engine, create_session_factory, session_scope
from oge_bot.db.models import Fact, FactSource, Question, Source, Topic
from oge_bot.domain.questions import generate_questions


class SourceIn(BaseModel):
    code: str
    title: str
    url: str
    publisher: str | None = None
    license: str | None = None
    authority: str = "other"
    status: str = "pending"
    notes: str | None = None


class TopicIn(BaseModel):
    slug: str
    title: str
    parent: str | None = None


class FactSourceIn(BaseModel):
    source: str
    quote: str = ""


class FactIn(BaseModel):
    code: str
    topic: str | None = None
    type: str = "event"
    title: str
    aliases: list[str] = Field(default_factory=list)
    short_answer: str | None = None
    custom_question: str | None = None
    date_start: int | None = None
    date_end: int | None = None
    summary: str = ""
    details: str | None = None
    status: str = "draft"
    sources: list[FactSourceIn] = Field(default_factory=list)


class ContentBundle(BaseModel):
    sources: list[SourceIn] = Field(default_factory=list)
    topics: list[TopicIn] = Field(default_factory=list)
    facts: list[FactIn] = Field(default_factory=list)


@dataclass
class ImportStats:
    sources_created: int = 0
    sources_updated: int = 0
    topics_created: int = 0
    topics_updated: int = 0
    facts_created: int = 0
    facts_updated: int = 0
    questions_created: int = 0
    questions_updated: int = 0


async def import_bundle(
    session: AsyncSession,
    bundle: ContentBundle,
    *,
    approve: bool = False,
) -> ImportStats:
    stats = ImportStats()

    source_map: dict[str, Source] = {}
    for source_in in bundle.sources:
        source = await session.scalar(select(Source).where(Source.code == source_in.code))
        if source is None:
            source = Source(
                code=source_in.code,
                title=source_in.title,
                url=source_in.url,
                publisher=source_in.publisher,
                license=source_in.license,
                authority=source_in.authority,
                status=source_in.status,
                notes=source_in.notes,
            )
            session.add(source)
            stats.sources_created += 1
        else:
            source.title = source_in.title
            source.url = source_in.url
            source.publisher = source_in.publisher
            source.license = source_in.license
            source.authority = source_in.authority
            source.notes = source_in.notes
            if source.status != "verified":
                source.status = source_in.status
            stats.sources_updated += 1
        await session.flush()
        source_map[source.code] = source

    topic_map: dict[str, Topic] = {}
    for topic_in in bundle.topics:
        topic = await session.scalar(select(Topic).where(Topic.slug == topic_in.slug))
        if topic is None:
            topic = Topic(slug=topic_in.slug, title=topic_in.title, parent_id=None)
            session.add(topic)
            stats.topics_created += 1
        else:
            topic.title = topic_in.title
            stats.topics_updated += 1
        await session.flush()
        topic_map[topic.slug] = topic
    for topic_in in bundle.topics:
        if topic_in.parent:
            parent = topic_map.get(topic_in.parent)
            if parent is None:
                raise ValueError(f"Неизвестная родительская тема: {topic_in.parent}")
            topic_map[topic_in.slug].parent_id = parent.id
    await session.flush()

    for fact_in in bundle.facts:
        topic = topic_map.get(fact_in.topic) if fact_in.topic else None
        if fact_in.topic and topic is None:
            raise ValueError(f"Неизвестная тема факта {fact_in.code}: {fact_in.topic}")

        fact_sources: list[tuple[Source, str]] = []
        for link in fact_in.sources:
            source = source_map.get(link.source)
            if source is None:
                source = await session.scalar(select(Source).where(Source.code == link.source))
            if source is None:
                raise ValueError(f"Неизвестный источник {link.source} у факта {fact_in.code}")
            fact_sources.append((source, link.quote))

        fact_stmt = (
            select(Fact)
            .where(Fact.code == fact_in.code)
            .options(selectinload(Fact.fact_sources).selectinload(FactSource.source))
        )
        fact = await session.scalar(fact_stmt)
        if fact is None:
            fact = Fact(code=fact_in.code, fact_sources=[])
            session.add(fact)
            stats.facts_created += 1
        else:
            stats.facts_updated += 1

        fact.topic_id = topic.id if topic else None
        fact.type = fact_in.type
        fact.title = fact_in.title
        fact.aliases = list(fact_in.aliases)
        fact.short_answer = fact_in.short_answer
        fact.custom_question = fact_in.custom_question
        fact.date_start = fact_in.date_start
        fact.date_end = fact_in.date_end
        fact.summary = fact_in.summary
        fact.details = fact_in.details
        fact.status = "verified" if approve else "draft"
        await session.flush()

        fact.fact_sources.clear()
        for source, quote in fact_sources:
            fact.fact_sources.append(FactSource(source=source, quote=quote))
        await session.flush()

        for generated in generate_questions(fact):
            question = await session.scalar(
                select(Question).where(Question.fact_id == fact.id, Question.kind == generated.kind)
            )
            if question is None:
                question = Question(fact_id=fact.id, kind=generated.kind)
                session.add(question)
                stats.questions_created += 1
            else:
                stats.questions_updated += 1
            question.prompt = generated.prompt
            question.correct_answer = generated.correct_answer
            question.accepted_answers = generated.accepted_answers
            question.explanation = generated.explanation
            question.status = "verified" if approve else "draft"
            await session.flush()

    return stats


async def import_file(path: Path, *, approve: bool = False) -> ImportStats:
    data = json.loads(path.read_text(encoding="utf-8"))
    bundle = ContentBundle.model_validate(data)
    engine = create_engine()
    session_factory = create_session_factory(engine)
    try:
        async with session_scope(session_factory) as session:
            return await import_bundle(session, bundle, approve=approve)
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Импорт контента (JSON) в факт-банк")
    parser.add_argument("--file", type=Path, required=True, help="Путь к JSON-файлу")
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Пометить импортированные факты/вопросы как verified (только для dev-фикстур!)",
    )
    args = parser.parse_args()
    settings = get_settings()
    settings.ensure_data_dir()
    stats = asyncio.run(import_file(args.file, approve=args.approve))
    print(
        "Импорт завершён: "
        f"sources +{stats.sources_created}/~{stats.sources_updated}, "
        f"topics +{stats.topics_created}/~{stats.topics_updated}, "
        f"facts +{stats.facts_created}/~{stats.facts_updated}, "
        f"questions +{stats.questions_created}/~{stats.questions_updated}"
    )


if __name__ == "__main__":
    main()
