from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from oge_bot.db.models import Fact, Question, Source
from oge_bot.importer import ContentBundle, import_bundle

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "dev_history.json"


@pytest.mark.asyncio
async def test_import_dev_fixture_is_draft_by_default(session: AsyncSession) -> None:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    bundle = ContentBundle.model_validate(data)
    stats = await import_bundle(session, bundle)

    assert stats.facts_created == len(bundle.facts)
    assert stats.questions_created == len(bundle.facts)
    assert stats.sources_created == 1

    statuses = set((await session.execute(select(Fact.status))).scalars().all())
    assert statuses == {"draft"}
    q_statuses = set((await session.execute(select(Question.status))).scalars().all())
    assert q_statuses == {"draft"}

    for fact in (await session.execute(select(Fact))).scalars().all():
        assert fact.fact_sources
        assert fact.fact_sources[0].quote


@pytest.mark.asyncio
async def test_reimport_approve_marks_verified_and_is_idempotent(
    session: AsyncSession,
) -> None:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    bundle = ContentBundle.model_validate(data)
    await import_bundle(session, bundle)
    stats = await import_bundle(session, bundle, approve=True)

    assert stats.facts_created == 0
    assert stats.questions_created == 0
    assert stats.facts_updated == len(bundle.facts)
    assert stats.questions_updated == len(bundle.facts)

    fact_count = await session.scalar(select(func.count(Fact.id)))
    question_count = await session.scalar(select(func.count(Question.id)))
    assert fact_count == len(bundle.facts)
    assert question_count == len(bundle.facts)

    statuses = set((await session.execute(select(Fact.status))).scalars().all())
    assert statuses == {"verified"}
    q_statuses = set((await session.execute(select(Question.status))).scalars().all())
    assert q_statuses == {"verified"}

    # Dev-fixture source остаётся pending: LLM-пояснения по нему не вызываются.
    source = await session.scalar(select(Source))
    assert source is not None
    assert source.status == "pending"


@pytest.mark.asyncio
async def test_reimport_resets_verified_fact_to_draft(session: AsyncSession) -> None:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    bundle = ContentBundle.model_validate(data)
    await import_bundle(session, bundle, approve=True)
    await import_bundle(session, bundle, approve=False)
    statuses = set((await session.execute(select(Fact.status))).scalars().all())
    assert statuses == {"draft"}


@pytest.mark.asyncio
async def test_unknown_source_raises(session: AsyncSession) -> None:
    with pytest.raises(ValueError):
        await import_bundle(
            session,
            ContentBundle.model_validate(
                {
                    "facts": [
                        {
                            "code": "bad",
                            "type": "event",
                            "title": "X",
                            "date_start": 1000,
                            "sources": [{"source": "missing"}],
                        }
                    ]
                }
            ),
        )
