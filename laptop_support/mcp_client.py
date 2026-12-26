"""Підключення до MCP-сервера ноутбука (mcp_server.py) через stdio.

Один прогін — одна сесія, тобто один процес сервера: виклики інструментів ідуть по черзі, і дві дії
агента не затирають одна одну у файлі дій.
"""

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp import ClientSession

from laptop_support import config

SERVER_NAME = "laptop"


def _connections() -> dict[str, dict]:
    """Як запустити сервер: {назва: параметри}. Ключа OpenAI сервер не отримує, він йому не потрібен."""
    return {
        SERVER_NAME: {
            "transport": "stdio",
            "command": sys.executable,  # той самий Python, що й у проєкту, а не перший-ліпший із PATH
            "args": [str(config.PROJECT_DIR / "mcp_server.py")],
            # сервер — окремий процес, тож шлях до файлу дій передаємо явно: тести підміняють його своїм
            "env": {"LAPTOP_ACTIONS_PATH": str(config.ACTIONS_PATH)},
        }
    }


@asynccontextmanager
async def laptop_session() -> AsyncIterator[ClientSession]:
    """Сесія з сервером ноутбука: процес сервера живе, доки триває блок async with."""
    client = MultiServerMCPClient(_connections())
    async with client.session(SERVER_NAME) as session:
        yield session
