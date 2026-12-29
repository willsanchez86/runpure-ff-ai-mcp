"""The registered operations and their hashes (spec section 3)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources


@dataclass(frozen=True)
class Operation:
    """One registered operation."""

    name: str
    document: str
    sha256: str
    is_write: bool


def _load() -> dict[str, Operation]:
    operations: dict[str, Operation] = {}
    folder = resources.files("runpure_ff_ai_mcp.graphql_client.operations")
    for entry in sorted(folder.iterdir(), key=lambda item: item.name):
        if not entry.name.endswith(".graphql"):
            continue
        # the hash must not depend on how Git wrote the line endings
        document = entry.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        name = entry.name.removesuffix(".graphql")
        digest = hashlib.sha256(document.encode()).hexdigest()
        operations[name] = Operation(name, document, digest, document.startswith("mutation"))
    return operations


OPERATIONS = _load()
"""Every registered operation by name."""


def manifest() -> dict[str, str]:
    """Hash to document, in the form the backend's `persisted/mcp.json` uses."""
    return {f"sha256:{operation.sha256}": operation.document for operation in OPERATIONS.values()}
