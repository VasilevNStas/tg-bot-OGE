from __future__ import annotations

import html
from dataclasses import dataclass

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import CallbackQuery, Message
from sqlalchemy import Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from oge_bot.bot.keyboards import (
    back_to_topics_keyboard,
    question_keyboard,
    result_keyboard,
    topics_keyboard,
)
from oge_bot.config import Settings
from oge_bot.db.base import session_scope
from oge_bot.db.models import Attempt, Fact, FactSource, Question, Topic
from oge_bot.domain.normalization import trim_input
from oge_bot.llm.service import LlmService
from oge_bot.services.answers import ensure_user, submit_answer

router = Router(name="quiz")


@dataclass
class AppDeps:
    settings: Settings
    session_factory: async_sessionmaker[AsyncSession]
    llm: LlmService


class QuizStates(StatesGroup):
    waiting_answer = State()
    waiting_question = State()


def _question_with_fact() -> Select[Question]:
    return select(Question).options(
        selectinload(Question.fact)
        .selectinload(Fact.fact_sources)
        .selectinload(FactSource.source)
    )


def _esc(value: str | None) -> str:
    return html.escape(value or "", quote=True)


def _parse_id(data: str | None, prefix: str) -> int | None:
    if not data or not data.startswith(prefix):
        return None
    try:
        return int(data[len(prefix) :])
    except ValueError:
        return None


async def _topic_buttons(session: AsyncSession) -> list[tuple[int, str]]:
    stmt = (
        select(Topic.id, Topic.title)
        .join(Fact, Fact.topic_id == Topic.id)
        .join(Question, Question.fact_id == Fact.id)
        .where(Fact.status == "verified", Question.status == "verified")
        .group_by(Topic.id)
        .order_by(Topic.title)
    )
    rows = (await session.execute(stmt)).all()
    return [(int(row[0]), str(row[1])) for row in rows]


async def _pick_question(session: AsyncSession, topic_id: int | None) -> Question | None:
    stmt = (
        _question_with_fact()
        .join(Fact, Fact.id == Question.fact_id)
        .where(Fact.status == "verified", Question.status == "verified")
    )
    if topic_id is not None:
        stmt = stmt.where(Fact.topic_id == topic_id)
    stmt = stmt.order_by(func.random()).limit(1)
    return await session.scalar(stmt)


def _has_grounded_sources(question: Question) -> bool:
    fact = question.fact
    for link in fact.fact_sources:
        if link.source.status == "verified" and link.quote and link.quote.strip():
            return True
    return False


def _sources_html(question: Question) -> str:
    lines: list[str] = []
    for link in question.fact.fact_sources:
        source = link.source
        if source.status != "verified":
            continue
        if source.url.startswith(("http://", "https://")):
            lines.append(f'• <a href="{_esc(source.url)}">{_esc(source.title)}</a>')
        else:
            lines.append(f"• {_esc(source.title)}")
    if not lines:
        return ""
    return "\n\nИсточники:\n" + "\n".join(lines)


async def _show_topics(message_or_callback: Message | CallbackQuery, session: AsyncSession) -> None:
    topics = await _topic_buttons(session)
    text = "Выберите тему:"
    if not topics:
        text = "Пока нет проверенных вопросов. Контент ещё не добавлен — загляните позже."
    keyboard = topics_keyboard(topics) if topics else None
    if isinstance(message_or_callback, CallbackQuery):
        await message_or_callback.message.edit_text(text, reply_markup=keyboard)  # type: ignore[union-attr]
        await message_or_callback.answer()
    else:
        await message_or_callback.answer(text, reply_markup=keyboard)


@router.message(CommandStart())
async def cmd_start(message: Message, deps: AppDeps, state: FSMContext) -> None:
    await state.clear()
    async with session_scope(deps.session_factory) as session:
        topics = await _topic_buttons(session)
    intro = (
        "Привет! Я помогу подготовиться к ОГЭ по истории.\n"
        "Отвечайте коротко: год, термин, название события или партии.\n\n"
        "Команды: /topics — темы, /stats — статистика, /mistakes — работа над ошибками."
    )
    if topics:
        await message.answer(intro + "\n\nВыберите тему:", reply_markup=topics_keyboard(topics))
    else:
        await message.answer(intro + "\n\nПока нет проверенных вопросов — контент ещё не добавлен.")


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "/topics — выбрать тему\n"
        "/stats — моя статистика\n"
        "/mistakes — последние ошибки\n"
        "/cancel — сбросить текущий вопрос"
    )


@router.message(Command("cancel"))
async def cmd_cancel(message: Message, deps: AppDeps, state: FSMContext) -> None:
    await state.clear()
    async with session_scope(deps.session_factory) as session:
        await _show_topics(message, session)


@router.message(Command("topics"))
async def cmd_topics(message: Message, deps: AppDeps, state: FSMContext) -> None:
    await state.clear()
    async with session_scope(deps.session_factory) as session:
        await _show_topics(message, session)


@router.callback_query(F.data == "topics")
async def cb_topics(callback: CallbackQuery, deps: AppDeps, state: FSMContext) -> None:
    await state.clear()
    async with session_scope(deps.session_factory) as session:
        await _show_topics(callback, session)


@router.callback_query(F.data == "stats")
async def cb_stats_shortcut(callback: CallbackQuery, deps: AppDeps) -> None:
    await callback.answer()
    async with session_scope(deps.session_factory) as session:
        text = await _stats_text(session, callback.from_user.id)
    await callback.message.answer(text)  # type: ignore[union-attr]


async def _start_question(
    message: Message,
    session: AsyncSession,
    deps: AppDeps,
    state: FSMContext,
    topic_id: int | None,
) -> None:
    question = await _pick_question(session, topic_id)
    if question is None:
        await message.answer(
            "В этой теме пока нет проверенных вопросов.",
            reply_markup=back_to_topics_keyboard(),
        )
        return
    await state.set_state(QuizStates.waiting_answer)
    await state.update_data(question_id=question.id, topic_id=topic_id)
    await message.answer(
        f"❓ {_esc(question.prompt)}\n\n<i>Напишите короткий ответ сообщением.</i>",
        reply_markup=question_keyboard(topic_id),
    )


@router.callback_query(F.data.startswith("topic:"))
async def cb_topic(callback: CallbackQuery, deps: AppDeps, state: FSMContext) -> None:
    topic_id = _parse_id(callback.data, "topic:")
    if topic_id is None:
        await callback.answer("Неверная тема", show_alert=True)
        return
    await callback.answer()
    async with session_scope(deps.session_factory) as session:
        if callback.message is None:
            return
        await _start_question(callback.message, session, deps, state, topic_id)  # type: ignore[arg-type]


@router.callback_query(F.data.startswith("next:"))
async def cb_next(callback: CallbackQuery, deps: AppDeps, state: FSMContext) -> None:
    topic_id = _parse_id(callback.data, "next:")
    await callback.answer()
    async with session_scope(deps.session_factory) as session:
        if callback.message is None:
            return
        await _start_question(callback.message, session, deps, state, topic_id)  # type: ignore[arg-type]


@router.message(QuizStates.waiting_answer, F.text)
async def handle_answer(message: Message, deps: AppDeps, state: FSMContext) -> None:
    if message.from_user is None or message.text is None:
        return
    data = await state.get_data()
    question_id = data.get("question_id")
    if not isinstance(question_id, int):
        await message.answer("Вопрос потерян. Нажмите /topics, чтобы начать заново.")
        await state.clear()
        return

    async with session_scope(deps.session_factory) as session:
        user = await ensure_user(
            session,
            user_id=message.from_user.id,
            username=message.from_user.username,
            first_name=message.from_user.first_name,
        )
        if user.is_blocked:
            await state.clear()
            await message.answer("Доступ ограничен.")
            return
        question = await session.scalar(
            _question_with_fact().where(Question.id == question_id)
        )
        if question is None or question.status != "verified":
            await state.clear()
            await message.answer("Вопрос больше недоступен. Выберите тему заново: /topics")
            return
        result, attempt = await submit_answer(
            session, deps.llm, user=user, question=question, raw_answer=message.text
        )

        lines: list[str] = []
        if result.verdict == "correct":
            lines.append("✅ <b>Верно!</b>")
        elif result.verdict == "uncertain":
            lines.append("🤔 <b>Не могу уверенно оценить ответ</b> — он не засчитан как ошибка.")
            lines.append(f"Эталон: <b>{_esc(question.correct_answer)}</b>")
        else:
            lines.append("❌ <b>Неверно.</b>")
            lines.append(f"Правильный ответ: <b>{_esc(question.correct_answer)}</b>")
        if result.reason and result.verdict != "correct":
            lines.append(f"<i>{_esc(result.reason)}</i>")
        if question.explanation:
            lines.append(_esc(question.explanation))
        sources = _sources_html(question)
        if sources:
            lines.append(sources)

        can_llm = deps.llm.available and _has_grounded_sources(question)
        await state.set_state(None)
        await state.update_data(
            question_id=question.id,
            topic_id=question.fact.topic_id,
            attempt_id=attempt.id,
        )
        await message.answer(
            "\n\n".join(lines),
            reply_markup=result_keyboard(
                attempt.id,
                question.fact.topic_id,
                can_explain=can_llm,
                can_ask=can_llm,
            ),
        )


async def _explanation_text(
    session: AsyncSession,
    deps: AppDeps,
    *,
    attempt_id: int,
    user_id: int,
    user_question: str,
) -> str | None:
    attempt = await session.get(Attempt, attempt_id)
    if attempt is None or attempt.user_id != user_id:
        return None
    question = await session.scalar(
        _question_with_fact().where(Question.id == attempt.question_id)
    )
    if question is None:
        return None

    fallback = ""
    if question.explanation:
        fallback += _esc(question.explanation)
    sources = _sources_html(question)
    if sources:
        fallback += ("\n\n" if fallback else "") + sources

    can_llm = deps.llm.available and _has_grounded_sources(question)
    if not can_llm:
        return fallback or "Проверенных материалов для подробного объяснения пока нет."
    result = await deps.llm.explain(
        session,
        fact=question.fact,
        user_question=user_question,
        user_id=attempt.user_id,
    )
    if result is None:
        return fallback or "Не удалось получить подтверждённое объяснение."
    parts = [f"💡 {_esc(result.answer)}"]
    links = []
    for source in result.sources:
        if source.url.startswith(("http://", "https://")):
            links.append(f'• <a href="{_esc(source.url)}">{_esc(source.title)}</a>')
        else:
            links.append(f"• {_esc(source.title)}")
    if links:
        parts.append("Источники:\n" + "\n".join(links))
    return "\n\n".join(parts)


@router.callback_query(F.data.startswith("explain:"))
async def cb_explain(callback: CallbackQuery, deps: AppDeps) -> None:
    attempt_id = _parse_id(callback.data, "explain:")
    if attempt_id is None or callback.from_user is None or callback.message is None:
        await callback.answer("Неверный запрос", show_alert=True)
        return
    await callback.answer("Готовлю объяснение…")
    async with session_scope(deps.session_factory) as session:
        attempt = await session.get(Attempt, attempt_id)
        student_answer = attempt.answer_text if attempt is not None else ""
        prompt = (
            f"Поясни подробнее вопрос. Мой ответ: {student_answer}"
            if student_answer
            else "Поясни подробнее"
        )
        text = await _explanation_text(
            session,
            deps,
            attempt_id=attempt_id,
            user_id=callback.from_user.id,
            user_question=prompt,
        )
        if text is None:
            text = "Попытка не найдена."
        await callback.message.answer(text)


@router.callback_query(F.data.startswith("ask:"))
async def cb_ask(callback: CallbackQuery, deps: AppDeps, state: FSMContext) -> None:
    attempt_id = _parse_id(callback.data, "ask:")
    if attempt_id is None or callback.message is None:
        await callback.answer("Неверный запрос", show_alert=True)
        return
    await callback.answer()
    await state.set_state(QuizStates.waiting_question)
    await state.update_data(attempt_id=attempt_id)
    await callback.message.answer(
        "Напишите свой вопрос по этой теме (до 300 символов). /cancel — отмена."
    )


@router.message(QuizStates.waiting_question, F.text)
async def handle_free_question(message: Message, deps: AppDeps, state: FSMContext) -> None:
    if message.from_user is None or message.text is None:
        return
    data = await state.get_data()
    attempt_id = data.get("attempt_id")
    await state.set_state(None)
    if not isinstance(attempt_id, int):
        await message.answer("Не нашёл контекст вопроса. Нажмите /topics.")
        return
    question_text = trim_input(message.text, 300)
    async with session_scope(deps.session_factory) as session:
        text = await _explanation_text(
            session,
            deps,
            attempt_id=attempt_id,
            user_id=message.from_user.id,
            user_question=question_text,
        )
    await message.answer(text or "Попытка не найдена.")


async def _stats_text(session: AsyncSession, user_id: int) -> str:
    total = await session.scalar(select(func.count(Attempt.id)).where(Attempt.user_id == user_id))
    correct = await session.scalar(
        select(func.count(Attempt.id)).where(
            Attempt.user_id == user_id, Attempt.verdict == "correct"
        )
    )
    total_i = int(total or 0)
    correct_i = int(correct or 0)
    if total_i == 0:
        return "Вы ещё не ответили ни на один вопрос. Начните: /topics"
    percent = round(correct_i * 100 / total_i)
    return (
        f"📊 Ваша статистика:\nВсего ответов: {total_i}\nВерных: {correct_i}\nТочность: {percent}%"
    )


@router.message(Command("stats"))
async def cmd_stats(message: Message, deps: AppDeps) -> None:
    if message.from_user is None:
        return
    async with session_scope(deps.session_factory) as session:
        await message.answer(await _stats_text(session, message.from_user.id))


@router.message(Command("mistakes"))
async def cmd_mistakes(message: Message, deps: AppDeps) -> None:
    if message.from_user is None:
        return
    async with session_scope(deps.session_factory) as session:
        stmt = (
            select(Attempt, Question)
            .join(Question, Question.id == Attempt.question_id)
            .where(Attempt.user_id == message.from_user.id, Attempt.verdict == "incorrect")
            .order_by(Attempt.created_at.desc())
            .limit(5)
        )
        rows = (await session.execute(stmt)).all()
        if not rows:
            await message.answer("Ошибок пока нет — так держать!")
            return
        blocks: list[str] = ["📕 <b>Последние ошибки:</b>"]
        for attempt, question in rows:
            blocks.append(
                f"❓ {_esc(question.prompt)}\n"
                f"Ваш ответ: {_esc(attempt.answer_text)}\n"
                f"Правильно: <b>{_esc(question.correct_answer)}</b>"
            )
        await message.answer("\n\n".join(blocks))


@router.message(F.text)
async def fallback(message: Message) -> None:
    await message.answer("Чтобы начать, нажмите /start или /topics.")
