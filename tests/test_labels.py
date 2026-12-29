"""The notebook loads a trace and saves a label (MA-17)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from runpure_ff_ai_mcp.tracing.labels import Labels, trace_files
from runpure_ff_ai_mcp.tracing.record import Recorder


def cells() -> list[dict[str, Any]]:
    notebook = json.loads(Path("notebooks/label_traces.ipynb").read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_the_notebook_holds_no_output() -> None:
    assert all(cell["outputs"] == [] and cell["execution_count"] is None for cell in cells())


def test_the_notebook_loads_a_trace_and_saves_a_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = [cell["source"] for cell in cells()]
    recorder = Recorder(tmp_path / "traces")
    for question in ("first question", "second question"):
        with recorder.span("request", "request", new_run=True, user_message=question):
            pass
    Recorder(tmp_path / "traces" / "server")
    monkeypatch.chdir(tmp_path)
    scope: dict[str, Any] = {}
    for source in sources[:2]:
        exec(source, scope)  # noqa: S102
    shown = capsys.readouterr().out
    assert "0 of 2 labeled" in shown
    assert "first question" in shown
    exec(sources[2].replace('label = ""', 'label = "my words"'), scope)  # noqa: S102
    exec(sources[3], scope)  # noqa: S102
    shown = capsys.readouterr().out
    assert "1 of 2 labeled" in shown
    assert "my words" in shown
    exec(sources[1], scope)  # noqa: S102
    assert "second question" in capsys.readouterr().out


def test_bad_labels_are_refused_and_server_files_are_not_runs(tmp_path: Path) -> None:
    labels = Labels(tmp_path / "labels.json")
    with pytest.raises(ValueError, match="trace id"):
        labels.save("../x", "label")
    with pytest.raises(ValueError, match="write a label"):
        labels.save("ab" * 16, "  ")
    server = tmp_path / "traces" / "server" / "2026-12-03"
    server.mkdir(parents=True)
    (server / f"{'ab' * 16}.jsonl").write_text("{}", encoding="utf-8")
    assert trace_files(tmp_path / "traces") == {}
