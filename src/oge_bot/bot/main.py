from __future__ import annotations

import asyncio
import logging

import httpx
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage

from oge_bot.bot.handlers import AppDeps, router
from oge_bot.config import Settings, get_settings
from oge_bot.db.base import create_engine, create_session_factory
from oge_bot.llm.client import LLMClient
from oge_bot.llm.service import LlmService

logger = logging.getLogger(__name__)


async def run_bot(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    if not settings.bot_token:
        raise RuntimeError("BOT_TOKEN не задан в .env")

    engine = create_engine(settings)
    session_factory = create_session_factory(engine)
    http_client = httpx.AsyncClient()
    llm = LlmService(settings, LLMClient(settings, http_client))

    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher(storage=MemoryStorage())
    deps = AppDeps(settings=settings, session_factory=session_factory, llm=llm)
    dp["deps"] = deps
    dp.include_router(router)

    try:
        await dp.start_polling(bot)
    finally:
        await http_client.aclose()
        await engine.dispose()
        await bot.session.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_bot())


if __name__ == "__main__":
    main()
