"""Test helper: reach registered FastMCP tool callables via the public API."""

import asyncio
import threading
from collections.abc import Callable, Coroutine
from typing import Any


def _run_sync(coro_factory: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    """Run a coroutine to completion from sync code, inside or outside a loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    box: dict[str, Any] = {}

    def worker() -> None:
        try:
            box["value"] = asyncio.run(coro_factory())
        except BaseException as exc:  # noqa: BLE001 - re-raised in caller
            box["error"] = exc

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def get_tool_fn(app: Any, name: str) -> Callable[..., Any]:
    """Return the undecorated callable registered as tool ``name``.

    Raises KeyError if the tool is not registered.
    """
    tool = _run_sync(lambda: app.get_tool(name))
    if tool is None:
        raise KeyError(name)
    return tool.fn


def list_tool_names(app: Any) -> list[str]:
    """Return the names of all tools registered on ``app``."""
    tools = _run_sync(lambda: app.list_tools())
    return [t.name for t in tools]
