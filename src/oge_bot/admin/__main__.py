from __future__ import annotations

import uvicorn

from oge_bot.admin.app import create_admin_app
from oge_bot.config import get_settings


def main() -> None:
    settings = get_settings()
    app = create_admin_app(settings)
    uvicorn.run(app, host=settings.admin_host, port=settings.admin_port)


if __name__ == "__main__":
    main()
