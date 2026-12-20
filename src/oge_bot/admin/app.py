from __future__ import annotations

import html
import secrets
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI
from sqladmin import Admin, BaseView, ModelView, expose
from sqladmin.authentication import AuthenticationBackend
from sqladmin.filters import AllUniqueStringValuesFilter, BooleanFilter, ForeignKeyFilter
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from starlette.requests import Request
from starlette.responses import HTMLResponse

from oge_bot.config import Settings, get_settings
from oge_bot.db.models import (
    Attempt,
    Fact,
    LlmCall,
    Question,
    Source,
    Topic,
    User,
    VerdictCache,
)

READONLY = ("view", "delete")


class AdminAuth(AuthenticationBackend):
    def __init__(self, settings: Settings) -> None:
        super().__init__(secret_key=settings.admin_session_secret)
        self._settings = settings

    async def login(self, request: Request) -> bool:
        form = await request.form()
        username = str(form.get("username") or "")
        password = str(form.get("password") or "")
        ok_user = secrets.compare_digest(username, self._settings.admin_username)
        ok_pass = secrets.compare_digest(password, self._settings.admin_password)
        if ok_user and ok_pass:
            request.session.update({"admin": True})
            return True
        return False

    async def logout(self, request: Request) -> bool:
        request.session.clear()
        return True

    async def authenticate(self, request: Request) -> bool:
        return bool(request.session.get("admin"))


class SourceAdmin(ModelView, model=Source):
    name = "Источник"
    name_plural = "Источники"
    icon = "fa-solid fa-book"
    column_list = [Source.code, Source.title, Source.publisher, Source.authority, Source.status]
    column_searchable_list = [Source.code, Source.title, Source.publisher]
    column_filters = [
        AllUniqueStringValuesFilter(Source.status),
        AllUniqueStringValuesFilter(Source.authority),
    ]
    column_sortable_list = [Source.code, Source.status]
    form_columns = [
        Source.code,
        Source.title,
        Source.url,
        Source.publisher,
        Source.license,
        Source.authority,
        Source.status,
        Source.notes,
    ]


class TopicAdmin(ModelView, model=Topic):
    name = "Тема"
    name_plural = "Темы"
    icon = "fa-solid fa-folder-tree"
    column_list = [Topic.id, Topic.slug, Topic.title, Topic.parent_id]
    column_searchable_list = [Topic.slug, Topic.title]
    form_columns = [Topic.slug, Topic.title, Topic.parent_id]


class FactAdmin(ModelView, model=Fact):
    name = "Факт"
    name_plural = "Факты"
    icon = "fa-solid fa-database"
    column_list = [
        Fact.id,
        Fact.code,
        Fact.title,
        Fact.type,
        Fact.date_start,
        Fact.status,
        Fact.topic_id,
    ]
    column_searchable_list = [Fact.code, Fact.title]
    column_filters = [
        AllUniqueStringValuesFilter(Fact.status),
        AllUniqueStringValuesFilter(Fact.type),
        ForeignKeyFilter(Fact.topic_id, Topic.title),
    ]
    column_sortable_list = [Fact.code, Fact.status, Fact.date_start]
    form_columns = [
        Fact.code,
        Fact.topic_id,
        Fact.type,
        Fact.title,
        Fact.aliases,
        Fact.short_answer,
        Fact.custom_question,
        Fact.date_start,
        Fact.date_end,
        Fact.summary,
        Fact.details,
        Fact.status,
    ]


class QuestionAdmin(ModelView, model=Question):
    name = "Вопрос"
    name_plural = "Вопросы"
    icon = "fa-solid fa-circle-question"
    column_list = [
        Question.id,
        Question.fact_id,
        Question.kind,
        Question.prompt,
        Question.correct_answer,
        Question.status,
    ]
    column_searchable_list = [Question.prompt, Question.correct_answer]
    column_filters = [
        AllUniqueStringValuesFilter(Question.status),
        AllUniqueStringValuesFilter(Question.kind),
    ]
    form_columns = [
        Question.fact_id,
        Question.kind,
        Question.prompt,
        Question.correct_answer,
        Question.accepted_answers,
        Question.explanation,
        Question.status,
    ]


class UserAdmin(ModelView, model=User):
    name = "Пользователь"
    name_plural = "Пользователи"
    icon = "fa-solid fa-user"
    can_create = False
    can_delete = False
    column_list = [
        User.id,
        User.username,
        User.first_name,
        User.is_blocked,
        User.created_at,
        User.last_seen_at,
    ]
    column_searchable_list = [User.username, User.first_name]
    column_filters = [BooleanFilter(User.is_blocked)]
    form_columns = [User.username, User.first_name, User.is_blocked]


class AttemptAdmin(ModelView, model=Attempt):
    name = "Попытка"
    name_plural = "Попытки"
    icon = "fa-solid fa-list-check"
    can_create = False
    can_edit = False
    can_delete = False
    column_list = [
        Attempt.id,
        Attempt.user_id,
        Attempt.question_id,
        Attempt.answer_text,
        Attempt.verdict,
        Attempt.method,
        Attempt.confidence,
        Attempt.created_at,
    ]
    column_searchable_list = [Attempt.answer_text]
    column_filters = [
        AllUniqueStringValuesFilter(Attempt.verdict),
        AllUniqueStringValuesFilter(Attempt.method),
    ]
    column_sortable_list = [Attempt.created_at, Attempt.verdict]


class LlmCallAdmin(ModelView, model=LlmCall):
    name = "LLM-вызов"
    name_plural = "LLM-вызовы"
    icon = "fa-solid fa-robot"
    can_create = False
    can_edit = False
    can_delete = False
    column_list = [
        LlmCall.id,
        LlmCall.user_id,
        LlmCall.purpose,
        LlmCall.provider,
        LlmCall.model,
        LlmCall.tokens_in,
        LlmCall.tokens_out,
        LlmCall.cost_usd,
        LlmCall.status,
        LlmCall.created_at,
    ]
    column_filters = [
        AllUniqueStringValuesFilter(LlmCall.purpose),
        AllUniqueStringValuesFilter(LlmCall.provider),
        AllUniqueStringValuesFilter(LlmCall.status),
    ]
    column_sortable_list = [LlmCall.created_at, LlmCall.cost_usd]


class VerdictCacheAdmin(ModelView, model=VerdictCache):
    name = "Кэш вердиктов"
    name_plural = "Кэш вердиктов"
    icon = "fa-solid fa-memory"
    can_create = False
    can_edit = False
    can_delete = False
    column_list = [
        VerdictCache.id,
        VerdictCache.question_id,
        VerdictCache.verdict,
        VerdictCache.confidence,
        VerdictCache.model,
        VerdictCache.created_at,
    ]
    column_filters = [AllUniqueStringValuesFilter(VerdictCache.verdict)]


def make_dashboard_view(settings: Settings) -> type[BaseView]:
    class DashboardView(BaseView):
        name = "Дашборд"
        icon = "fa-solid fa-gauge"

        @expose("/dashboard", methods=["GET"])
        async def dashboard(self, request: Request) -> HTMLResponse:
            engine = build_sync_engine(settings)
            now = datetime.now(UTC)
            day_start = datetime(now.year, now.month, now.day, tzinfo=UTC)
            month_start = datetime(now.year, now.month, 1, tzinfo=UTC)
            try:
                with Session(engine) as session:
                    data = _collect_stats(session, day_start, month_start)
            finally:
                engine.dispose()
            return HTMLResponse(_render_dashboard(data))

    return DashboardView


def build_sync_engine(settings: Settings) -> Engine:
    engine = create_engine(
        settings.sync_database_url,
        connect_args={"check_same_thread": False}
        if settings.sync_database_url.startswith("sqlite")
        else {},
    )
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _pragma(dbapi_connection: Any, _record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()

    return engine


def _collect_stats(session: Session, day_start: datetime, month_start: datetime) -> dict[str, Any]:
    def count(stmt: Any) -> int:
        return int(session.scalar(stmt) or 0)

    sources = count(select(func.count(Source.id)))
    sources_verified = count(select(func.count(Source.id)).where(Source.status == "verified"))
    facts = count(select(func.count(Fact.id)))
    facts_verified = count(select(func.count(Fact.id)).where(Fact.status == "verified"))
    questions = count(select(func.count(Question.id)))
    questions_verified = count(select(func.count(Question.id)).where(Question.status == "verified"))
    users = count(select(func.count(User.id)))
    blocked = count(select(func.count(User.id)).where(User.is_blocked.is_(True)))
    attempts = count(select(func.count(Attempt.id)))
    correct = count(select(func.count(Attempt.id)).where(Attempt.verdict == "correct"))
    incorrect = count(select(func.count(Attempt.id)).where(Attempt.verdict == "incorrect"))
    uncertain = count(select(func.count(Attempt.id)).where(Attempt.verdict == "uncertain"))
    llm_calls_month = count(select(func.count(LlmCall.id)).where(LlmCall.created_at >= month_start))
    llm_calls_today = count(select(func.count(LlmCall.id)).where(LlmCall.created_at >= day_start))
    llm_errors_month = count(
        select(func.count(LlmCall.id)).where(
            LlmCall.created_at >= month_start, LlmCall.status != "ok"
        )
    )
    tokens_in_month = int(
        session.scalar(
            select(func.coalesce(func.sum(LlmCall.tokens_in), 0)).where(
                LlmCall.created_at >= month_start
            )
        )
        or 0
    )
    tokens_out_month = int(
        session.scalar(
            select(func.coalesce(func.sum(LlmCall.tokens_out), 0)).where(
                LlmCall.created_at >= month_start
            )
        )
        or 0
    )
    cost_month = float(
        session.scalar(
            select(func.coalesce(func.sum(LlmCall.cost_usd), 0.0)).where(
                LlmCall.created_at >= month_start
            )
        )
        or 0.0
    )
    recent_attempts = session.execute(
        select(Attempt, Question)
        .join(Question, Question.id == Attempt.question_id)
        .order_by(Attempt.created_at.desc())
        .limit(10)
    ).all()
    recent_llm = (
        session.execute(select(LlmCall).order_by(LlmCall.created_at.desc()).limit(10))
        .scalars()
        .all()
    )
    return {
        "sources": sources,
        "sources_verified": sources_verified,
        "facts": facts,
        "facts_verified": facts_verified,
        "questions": questions,
        "questions_verified": questions_verified,
        "users": users,
        "blocked": blocked,
        "attempts": attempts,
        "correct": correct,
        "incorrect": incorrect,
        "uncertain": uncertain,
        "llm_calls_month": llm_calls_month,
        "llm_calls_today": llm_calls_today,
        "llm_errors_month": llm_errors_month,
        "tokens_in_month": tokens_in_month,
        "tokens_out_month": tokens_out_month,
        "cost_month": cost_month,
        "recent_attempts": recent_attempts,
        "recent_llm": recent_llm,
    }


def _esc(value: Any) -> str:
    return html.escape(str(value)) if value is not None else ""


def _render_dashboard(data: dict[str, Any]) -> str:
    decided = data["correct"] + data["incorrect"]
    accuracy = round(data["correct"] * 100 / decided) if decided else 0
    cards = [
        ("Пользователи", f"{data['users']} (заблокировано: {data['blocked']})"),
        ("Попытки", f"{data['attempts']}"),
        ("Точность", f"{accuracy}% ({data['correct']}/{decided})"),
        ("Неопределённые", f"{data['uncertain']}"),
        ("Источники", f"{data['sources']} (verified: {data['sources_verified']})"),
        ("Факты", f"{data['facts']} (verified: {data['facts_verified']})"),
        ("Вопросы", f"{data['questions']} (verified: {data['questions_verified']})"),
        (
            "LLM за месяц",
            f"вызовов: {data['llm_calls_month']}, ошибок: {data['llm_errors_month']}, "
            f"сегодня: {data['llm_calls_today']}",
        ),
        (
            "Токены за месяц",
            f"in: {data['tokens_in_month']}, out: {data['tokens_out_month']}",
        ),
        ("Расход за месяц", f"${data['cost_month']:.4f}"),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="label">{_esc(label)}</div>'
        f'<div class="value">{_esc(value)}</div></div>'
        for label, value in cards
    )
    attempt_rows = (
        "".join(
            "<tr>"
            f"<td>{_esc(attempt.id)}</td>"
            f"<td>{_esc(attempt.user_id)}</td>"
            f"<td>{_esc(attempt.verdict)}</td>"
            f"<td>{_esc(attempt.method)}</td>"
            f"<td>{_esc(attempt.answer_text)}</td>"
            f"<td>{_esc(question.prompt)}</td>"
            f"<td>{_esc(attempt.created_at)}</td>"
            "</tr>"
            for attempt, question in data["recent_attempts"]
        )
        or '<tr><td colspan="7">Пока нет попыток</td></tr>'
    )
    llm_rows = (
        "".join(
            "<tr>"
            f"<td>{_esc(call.created_at)}</td>"
            f"<td>{_esc(call.purpose)}</td>"
            f"<td>{_esc(call.provider)}</td>"
            f"<td>{_esc(call.model)}</td>"
            f"<td>{_esc(call.tokens_in)}/{_esc(call.tokens_out)}</td>"
            f"<td>{_esc(f'{call.cost_usd:.6f}')}</td>"
            f"<td>{_esc(call.status)}</td>"
            f"<td>{_esc(call.error)}</td>"
            "</tr>"
            for call in data["recent_llm"]
        )
        or '<tr><td colspan="8">Пока нет LLM-вызовов</td></tr>'
    )
    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>Дашборд — OGE Bot</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; margin: 24px; background: #f5f6fa; color: #1f2937; }}
h1 {{ font-size: 22px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; margin: 16px 0 28px; }}
.card {{ background: #fff; border-radius: 8px; padding: 14px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
.label {{ color: #6b7280; font-size: 12px; text-transform: uppercase; letter-spacing: .03em; }}
.value {{ font-size: 18px; font-weight: 600; margin-top: 6px; }}
table {{ width: 100%; border-collapse: collapse; background: #fff; margin-bottom: 28px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; font-size: 13px; vertical-align: top; }}
th {{ background: #f3f4f6; }}
a {{ color: #2563eb; }}
</style>
</head>
<body>
<h1>Дашборд проекта</h1>
<p><a href="/admin">← Назад в админку</a></p>
<div class="cards">{cards_html}</div>
<h2>Последние попытки</h2>
<table>
<thead><tr><th>ID</th><th>User</th><th>Вердикт</th><th>Метод</th><th>Ответ</th><th>Вопрос</th><th>Время</th></tr></thead>
<tbody>{attempt_rows}</tbody>
</table>
<h2>Последние LLM-вызовы</h2>
<table>
<thead><tr><th>Время</th><th>Цель</th><th>Провайдер</th><th>Модель</th><th>Токены in/out</th><th>Стоимость</th><th>Статус</th><th>Ошибка</th></tr></thead>
<tbody>{llm_rows}</tbody>
</table>
</body>
</html>"""


def create_admin_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_data_dir()
    app = FastAPI(title="OGE Bot Admin", docs_url=None, redoc_url=None)
    engine = build_sync_engine(settings)
    admin = Admin(
        app,
        engine=engine,
        base_url="/admin",
        title="OGE Bot Admin",
        authentication_backend=AdminAuth(settings),
    )
    for view in (
        SourceAdmin,
        TopicAdmin,
        FactAdmin,
        QuestionAdmin,
        UserAdmin,
        AttemptAdmin,
        LlmCallAdmin,
        VerdictCacheAdmin,
    ):
        admin.add_view(view)
    admin.add_base_view(make_dashboard_view(settings))
    return app
