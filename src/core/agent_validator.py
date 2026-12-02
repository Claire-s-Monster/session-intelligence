"""Validate agent names against real agent files under ~/.claude/agents and extract metadata."""

import difflib
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_AGENTS_ROOT_ENV = "SESSION_INTELLIGENCE_AGENTS_DIR"
_MODE_ENV = "SESSION_INTELLIGENCE_AGENT_VALIDATION"
_VALID_MODES = {"strict", "lenient", "off"}
_DEFAULT_AGENTS_ROOT = Path("~/.claude/agents").expanduser()
_DESCRIPTION_MAX_LEN = 500
_REFRESH_MIN_INTERVAL_SECONDS = 30.0

# Claude Code built-in subagent types: always valid, no agent file exists for them.
BUILTIN_AGENT_TYPES = frozenset(
    {
        "general-purpose",
        "Explore",
        "Plan",
        "Bash",
        "statusline-setup",
        "claude-code-guide",
        "web-fetch",
        "fork",
        "output-style-setup",
    }
)


class AgentNotFoundError(ValueError):
    """Raised when an agent name has no matching file and mode is strict."""


class AmbiguousAgentNameError(ValueError):
    """Raised when an agent name matches multiple files under different subdirs."""


@dataclass(frozen=True)
class ValidatedAgent:
    name: str
    agent_type: str
    description: str
    file_path: Path
    raw_frontmatter: dict[str, Any]


def _parse_frontmatter(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}

    if not text.startswith("---"):
        return {}

    end = text.find("---", 3)
    if end == -1:
        return {}

    try:
        data = yaml.safe_load(text[3:end])
        return data if isinstance(data, dict) else {}
    except yaml.YAMLError:
        return {}


def _normalize_description(raw: str) -> str:
    stripped = raw.strip()
    collapsed = re.sub(r"\s+", " ", stripped)
    if len(collapsed) > _DESCRIPTION_MAX_LEN:
        return collapsed[:_DESCRIPTION_MAX_LEN] + "…"
    return collapsed


class AgentValidator:
    def __init__(
        self,
        agents_root: Path | None = None,
        mode: str | None = None,
    ) -> None:
        self._agents_root = self._resolve_root(agents_root)
        self._mode = self._resolve_mode(mode)
        self._cache: dict[str, list[Path]] = {}
        self._last_refresh: float = float("-inf")

        if self._mode != "off":
            if self._agents_root is None or not self._agents_root.exists():
                logger.warning(
                    "agents_root %r does not exist — agent validation disabled",
                    self._agents_root,
                )
                self._mode = "off"
            else:
                try:
                    self._cache = self._build_cache()
                except OSError as exc:
                    logger.warning("initial agent scan failed (%s); cache starts empty", exc)

    @staticmethod
    def _resolve_root(agents_root: Path | None) -> Path:
        if agents_root is not None:
            return agents_root
        env_val = os.environ.get(_AGENTS_ROOT_ENV)
        if env_val:
            return Path(env_val)
        return _DEFAULT_AGENTS_ROOT

    @staticmethod
    def _resolve_mode(mode: str | None) -> str:
        if mode is not None:
            if mode not in _VALID_MODES:
                raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
            return mode
        env_val = os.environ.get(_MODE_ENV, "").lower()
        if env_val in _VALID_MODES:
            return env_val
        return "strict"

    def _build_cache(self) -> dict[str, list[Path]]:
        """Scan the agents root. Raises OSError if the scan is incomplete."""
        if not self._agents_root.is_dir():
            raise OSError(f"agents root unavailable: {self._agents_root}")

        errors: list[OSError] = []
        cache: dict[str, list[Path]] = {}
        for dirpath, _dirs, files in os.walk(self._agents_root, onerror=errors.append):
            for fname in files:
                if fname.endswith(".md"):
                    md_file = Path(dirpath) / fname
                    cache.setdefault(md_file.stem, []).append(md_file)
        if errors:
            raise OSError(f"incomplete agents scan under {self._agents_root}: {errors[0]}")
        return cache

    def _refresh_cache_if_due(self) -> bool:
        """Rebuild the name cache at most once per interval. Returns True if replaced.

        The cache is replaced only after a complete scan; a failed or partial scan
        keeps the previous cache (the attempt still counts toward the rate limit).
        """
        now = time.monotonic()
        if now - self._last_refresh < _REFRESH_MIN_INTERVAL_SECONDS:
            return False
        self._last_refresh = now
        try:
            new_cache = self._build_cache()
        except OSError as exc:
            logger.warning("agent cache refresh failed; keeping previous cache: %s", exc)
            return False
        self._cache = new_cache
        return True

    def _live_matches(self, agent_name: str) -> list[Path]:
        """Cached paths for a name that still exist on disk."""
        return [p for p in self._cache.get(agent_name, []) if p.is_file()]

    def validate(self, agent_name: str) -> ValidatedAgent | None:
        if self._mode == "off":
            return None

        is_builtin = agent_name in BUILTIN_AGENT_TYPES
        if is_builtin:
            # A local file of the same name supplies canonical metadata; otherwise
            # the built-in is accepted without one.
            local = self._live_matches(agent_name)
            if len(local) != 1:
                return None
            matches = local
        else:
            cached = self._cache.get(agent_name, [])
            matches = [p for p in cached if p.is_file()]
            # Miss or stale entry (file removed/replaced): rescan if rate limit allows.
            if (not matches or len(matches) != len(cached)) and self._refresh_cache_if_due():
                matches = self._live_matches(agent_name)

        if len(matches) > 1:  # only reachable for non-built-ins
            paths_str = ", ".join(str(p) for p in matches)
            raise AmbiguousAgentNameError(f"Multiple agent files named {agent_name!r}: {paths_str}")

        if len(matches) == 1:
            path = matches[0]
            frontmatter = _parse_frontmatter(path)
            raw_desc = frontmatter.get("description", "") or ""
            description = _normalize_description(str(raw_desc))
            agent_type = path.parent.name
            return ValidatedAgent(
                name=agent_name,
                agent_type=agent_type,
                description=description,
                file_path=path,
                raw_frontmatter=frontmatter,
            )

        # No match
        closest = self.find_closest(agent_name)
        if self._mode == "strict":
            raise AgentNotFoundError(
                f"Agent {agent_name!r} not found in {self._agents_root}. Closest matches: {closest}"
            )
        logger.warning(
            "Agent %r not found in %s (closest: %s)",
            agent_name,
            self._agents_root,
            closest,
        )
        return None

    def find_closest(self, agent_name: str, n: int = 5) -> list[str]:
        return difflib.get_close_matches(agent_name, self.list_known_agents(), n=n, cutoff=0.5)

    def list_known_agents(self) -> list[str]:
        return list(self._cache.keys())
