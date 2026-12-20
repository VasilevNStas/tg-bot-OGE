from __future__ import annotations

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup


def topics_keyboard(topics: list[tuple[int, str]]) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(text=title, callback_data=f"topic:{topic_id}")]
        for topic_id, title in topics
    ]
    rows.append([InlineKeyboardButton(text="📊 Моя статистика", callback_data="stats")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def question_keyboard(topic_id: int | None) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    if topic_id is not None:
        rows.append(
            [InlineKeyboardButton(text="⏭ Другой вопрос", callback_data=f"next:{topic_id}")]
        )
    rows.append([InlineKeyboardButton(text="📚 К темам", callback_data="topics")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def result_keyboard(
    attempt_id: int,
    topic_id: int | None,
    *,
    can_explain: bool,
    can_ask: bool,
) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    if can_explain:
        rows.append(
            [
                InlineKeyboardButton(
                    text="💡 Объяснить подробнее", callback_data=f"explain:{attempt_id}"
                )
            ]
        )
    if can_ask:
        rows.append(
            [InlineKeyboardButton(text="❓ Свой вопрос по теме", callback_data=f"ask:{attempt_id}")]
        )
    if topic_id is not None:
        rows.append(
            [InlineKeyboardButton(text="▶️ Следующий вопрос", callback_data=f"next:{topic_id}")]
        )
    rows.append([InlineKeyboardButton(text="📚 К темам", callback_data="topics")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def back_to_topics_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text="📚 К темам", callback_data="topics")]]
    )
