"""Removes credential-like text. Runs on every record just before it is written (D34)."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable

REMOVED = "[removed]"
MAX_TEXT = 40_000

_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
    re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}(?:\.[A-Za-z0-9_-]*)?"),
    re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{12,}"),
    re.compile(r"\b(?:gh[pousr]_|github_pat_|xox[abprs]-|AIza|AKIA)[A-Za-z0-9_-]{10,}"),
    re.compile(r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"),
    # inside JSON text the quotes are escaped, so backslashes are allowed around them
    re.compile(
        r"(?i)\b(?:authorization|proxy-authorization|cookie|set-cookie|x-api-key)\b[\\\"']*\s*[:=]\s*[^\r\n]{4,}"
    ),
    re.compile(
        r"(?i)\b(?:(?:api|access|refresh|id|client|secret|private)[_-]?(?:key|token|secret)|password|passwd|secret|token)\b"
        r"[\\\"']*\s*[:=]\s*[\\\"']*[^\s\\\"',;&}]{6,}"
    ),
    re.compile(r"https?://[^\s\"'<>]*[?&](?:code|state|token|access_token|id_token|code_challenge)=[^\s\"'<>]*"),
    re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@\"']+:[^\s/@\"']+@[^\s\"']+"),
    re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{48,}={0,2}(?![A-Za-z0-9+/_=-])"),
]

_SECRET_NAME = re.compile(r"(?i)(secret|token|password|passwd|api_?key|credential|service_account|database_url|cookie)")


def environment_secrets() -> list[str]:
    """Values of environment settings that hold secrets; used only to remove them from text."""
    return [value for name, value in os.environ.items() if _SECRET_NAME.search(name) and len(value) >= 8]


def scrub(text: str, secrets: Iterable[str] = ()) -> str:
    """Return the text with credentials removed and its length bounded."""
    for secret in secrets:
        text = text.replace(secret, REMOVED)
    for pattern in _PATTERNS:
        text = pattern.sub(REMOVED, text)
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + f" [cut: {len(text) - MAX_TEXT} more characters]"
    return text
