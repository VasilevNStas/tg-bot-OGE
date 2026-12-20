from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    bot_token: str = ""
    database_url: str = "sqlite+aiosqlite:///./data/oge.db"

    llm_enabled: bool = True
    llm_daily_calls_per_user: int = 30
    llm_monthly_budget_usd: float = 5.0
    llm_max_output_tokens: int = 300
    llm_timeout_seconds: float = 20.0
    llm_confidence_threshold: float = 0.75
    llm_price_input_per_mtok: float = 0.27
    llm_price_output_per_mtok: float = 1.10

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "deepseek/deepseek-chat"

    admin_username: str = "admin"
    admin_password: str = "change-me"
    admin_session_secret: str = "change-me-too"
    admin_host: str = "127.0.0.1"
    admin_port: int = 8080

    @property
    def database_path(self) -> str | None:
        prefix = "sqlite+aiosqlite:///"
        if self.database_url.startswith(prefix):
            return self.database_url[len(prefix) :]
        return None

    @property
    def sync_database_url(self) -> str:
        return self.database_url.replace("sqlite+aiosqlite://", "sqlite://")

    def ensure_data_dir(self) -> None:
        path = self.database_path
        if path and path != ":memory:":
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
