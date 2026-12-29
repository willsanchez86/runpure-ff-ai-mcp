"""Reads trace files and keeps the owner's labels (spec section 7; used by notebooks/label_traces.ipynb).

Failure categories are not defined in advance: a label is the owner's own words.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

_TRACE_ID = re.compile(r"[0-9a-f]{32}")


def trace_files(folder: Path) -> dict[str, Path]:
    """Every agent run by trace id, oldest first. The server's own files aren't runs."""
    files = [
        path
        for path in folder.rglob("*.jsonl")
        if _TRACE_ID.fullmatch(path.stem) and "server" not in path.relative_to(folder).parts
    ]
    return {path.stem: path for path in sorted(files, key=lambda item: (_started(item), item.name))}


def _started(path: Path) -> str:
    """When the run began; file times are too coarse to order runs saved close together."""
    return min((str(record["started"]) for record in load(path) if "started" in record), default="")


def load(path: Path) -> list[dict[str, Any]]:
    """The records of one run: the summary first, then its spans in order."""
    return [cast("dict[str, Any]", json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]


def describe(records: list[dict[str, Any]], width: int = 1_500) -> str:
    """The run as readable text."""
    hidden = {"record", "kind", "name", "span_id", "parent_id", "started", "ms", "status"}
    lines: list[str] = []
    for record in records:
        if record.get("record") == "run":
            lines.append(f"TRACE {record.get('trace_id')}  {record.get('counts')}")
            continue
        lines.append(
            f"\n{str(record.get('kind')).upper()}  {record.get('name')}  {record.get('ms')} ms  {record.get('status')}"
        )
        for key, value in record.items():
            if key not in hidden:
                text = str(value)
                lines.append(f"  {key}: {text[:width]}{' ...' if len(text) > width else ''}")
    return "\n".join(lines)


class Labels:
    """One JSON file: trace id to label, notes and time."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def all(self) -> dict[str, dict[str, str]]:
        """Every label saved so far."""
        if not self._path.exists():
            return {}
        return cast("dict[str, dict[str, str]]", json.loads(self._path.read_text(encoding="utf-8")))

    def save(self, trace_id: str, label: str, notes: str = "") -> None:
        """Save or replace one label. A written label is never model-made: only a person calls this."""
        if not _TRACE_ID.fullmatch(trace_id):
            raise ValueError("a trace id is 32 characters, 0-9 and a-f")
        if not label.strip():
            raise ValueError("write a label")
        labels = self.all()
        labels[trace_id] = {"label": label.strip(), "notes": notes.strip(), "at": datetime.now(UTC).isoformat()}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        waiting = self._path.with_suffix(".tmp")
        waiting.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
        waiting.replace(self._path)

    def progress(self, folder: Path) -> str:
        """How many runs are labeled."""
        runs = trace_files(folder)
        return f"{sum(1 for trace_id in runs if trace_id in self.all())} of {len(runs)} labeled"

    def next_unlabeled(self, folder: Path) -> str | None:
        """The oldest run without a label."""
        done = self.all()
        return next((trace_id for trace_id in trace_files(folder) if trace_id not in done), None)
