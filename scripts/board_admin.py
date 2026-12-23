"""Operator-only board administration (not reachable through any MCP tool).

    pixi run board-admin reset-secret <session_uuid> [--dsn DSN]

Clears a session's board secret so its next board_register mints a fresh one.
The database comes from the same config the server loads (DatabaseConfig.load).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

from core.board_engine import BoardEngine
from persistence import DatabaseConfig, create_database


async def reset_secret(session_uuid: str, dsn: str | None) -> bool:
    config = DatabaseConfig.load()
    if dsn:
        config.postgresql_dsn = dsn
    database = create_database(config=config)
    await database.initialize()
    try:
        result = await BoardEngine(lambda: database).admin_reset_secret(session_uuid)
    finally:
        await database.close()
    return bool(result["reset"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Board administration")
    sub = parser.add_subparsers(dest="command", required=True)
    reset = sub.add_parser("reset-secret", help="clear a session's board secret")
    reset.add_argument("session_uuid")
    reset.add_argument("--dsn", default=None, help="override the PostgreSQL DSN")
    args = parser.parse_args(argv)
    done = asyncio.run(reset_secret(args.session_uuid, args.dsn))
    print(f"secret reset for {args.session_uuid}" if done else f"no session {args.session_uuid}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
