"""The server's settings, read from the environment once and checked at startup."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

LOOPBACK_HOSTS = ("127.0.0.1", "::1", "localhost")


@dataclass(frozen=True)
class ServerSettings:
    """Checked settings."""

    backend_url: str
    host: str
    port: int
    path: str
    allowed_origins: tuple[str, ...]
    requests_per_minute: int
    trace_folder: Path
    reference_date: date | None


def read_settings(source: Mapping[str, str] | None = None) -> ServerSettings:
    """Read and check the settings. Until Phase 6 the server listens on this machine only."""
    env = os.environ if source is None else source
    host = env.get("RUNPURE_MCP_HOST", "127.0.0.1")
    if host not in LOOPBACK_HOSTS:
        raise ValueError("RUNPURE_MCP_HOST must be a loopback address until Phase 6")
    path = env.get("RUNPURE_MCP_PATH", "/mcp-server")
    if not re.fullmatch(r"/[A-Za-z0-9/_-]+", path):
        raise ValueError("RUNPURE_MCP_PATH must start with / and use letters, digits, / _ -")
    backend_url = env.get("RUNPURE_BACKEND_URL", "http://127.0.0.1:4000/graphql")
    if not re.match(r"http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?/", backend_url):
        raise ValueError("RUNPURE_BACKEND_URL must be a local address until Phase 6")
    origins = tuple(item.strip() for item in env.get("RUNPURE_MCP_ALLOWED_ORIGINS", "").split(",") if item.strip())
    reference = env.get("RUNPURE_REFERENCE_DATE")
    return ServerSettings(
        backend_url=backend_url,
        host=host,
        port=_number(env, "RUNPURE_MCP_PORT", 8190, 1, 65535),
        path=path,
        allowed_origins=origins,
        requests_per_minute=_number(env, "RUNPURE_MCP_REQUESTS_PER_MINUTE", 60, 1, 10_000),
        trace_folder=Path(env.get("RUNPURE_TRACE_FOLDER", "traces")) / "server",
        reference_date=date.fromisoformat(reference) if reference else None,
    )


def _number(env: Mapping[str, str], name: str, default: int, least: int, most: int) -> int:
    try:
        value = int(env.get(name, str(default)))
    except ValueError:
        raise ValueError(f"{name} must be a whole number") from None
    if not least <= value <= most:
        raise ValueError(f"{name} must be from {least} to {most}")
    return value
