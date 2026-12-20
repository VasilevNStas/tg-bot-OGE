from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from oge_bot.admin.app import create_admin_app
from oge_bot.config import Settings
from oge_bot.db.models import Base, Fact


def _prepare_db(settings: Settings) -> None:
    engine = create_engine(settings.sync_database_url)
    Base.metadata.create_all(engine)
    engine.dispose()


def test_admin_requires_auth_and_lists_pages(settings: Settings) -> None:
    _prepare_db(settings)
    app = create_admin_app(settings)
    with TestClient(app) as client:
        response = client.get("/admin/", follow_redirects=False)
        assert response.status_code in (302, 307)
        assert "login" in response.headers.get("location", "")

        bad = client.post(
            "/admin/login",
            data={"username": "admin", "password": "wrong"},
            follow_redirects=False,
        )
        assert bad.status_code != 302 or "login" in bad.headers.get("location", "")

        good = client.post(
            "/admin/login",
            data={"username": "admin", "password": "secret"},
            follow_redirects=False,
        )
        assert good.status_code == 302

        for path in (
            "/admin/dashboard",
            "/admin/source/list",
            "/admin/topic/list",
            "/admin/fact/list",
            "/admin/question/list",
            "/admin/user/list",
            "/admin/attempt/list",
            "/admin/llm-call/list",
            "/admin/verdict-cache/list",
            "/admin/fact/create",
            "/admin/question/create",
        ):
            page = client.get(path)
            assert page.status_code == 200, path

        dashboard = client.get("/admin/dashboard")
        assert "Дашборд проекта" in dashboard.text
        assert "Попытки" in dashboard.text


def test_admin_dashboard_escapes_user_content(settings: Settings) -> None:
    _prepare_db(settings)
    engine = create_engine(settings.sync_database_url)
    from sqlalchemy.orm import Session

    from oge_bot.db.models import Attempt, Question, User

    with Session(engine) as session:
        session.add(User(id=10, username="u", first_name="U"))
        session.add(
            Fact(
                code="f1",
                type="event",
                title="Test",
                date_start=1234,
                summary="",
                status="verified",
            )
        )
        session.flush()
        session.add(
            Question(
                fact_id=1,
                kind="event_year",
                prompt="<script>alert(1)</script>",
                correct_answer="1234",
                accepted_answers=["1234"],
                status="verified",
            )
        )
        session.flush()
        session.add(
            Attempt(
                user_id=10,
                question_id=1,
                answer_text="<b>injection</b>",
                verdict="incorrect",
                method="deterministic",
                confidence=1.0,
            )
        )
        session.commit()
    engine.dispose()

    app = create_admin_app(settings)
    with TestClient(app) as client:
        client.post("/admin/login", data={"username": "admin", "password": "secret"})
        page = client.get("/admin/dashboard")
        assert page.status_code == 200
        assert "<script>alert(1)</script>" not in page.text
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page.text
        assert "&lt;b&gt;injection&lt;/b&gt;" in page.text
