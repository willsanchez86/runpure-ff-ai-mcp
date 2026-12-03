"""Nothing that looks like a credential reaches a trace file (D34; MA-15, MA-16)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from runpure_ff_ai_mcp.tracing.clean import scrub
from runpure_ff_ai_mcp.tracing.record import Recorder, parse_traceparent, put

# built at run time so that no scanner mistakes these fakes for real credentials
JWT = "eyJhbGciOiJIUzI1NiJ9" + "." + "eyJzdWIiOiJmYWtlIn0" + "." + "c2lnbmF0dXJlLWZha2U"
FAKES = [
    JWT,
    "sk" + "-ant-" + "fake0123456789abcdef",
    "ghp" + "_" + "fake0123456789abcdefghij",
    "Bearer " + "fake-opaque-value-123",
    "AKIA" + "FAKEFAKEFAKE1234",
    "authorization: " + "Custom fakevalue99",
    '"x-api-key": "' + 'fakekeyvalue77"',
    "cookie=" + "session=fakecookie55",
    "client_secret=" + "fakeclientsecret11",
    '"refresh_token": "' + 'fakerefresh22"',
    "https://login.example/cb?code=" + "fakecode33&state=fakestate44",
    "mysql://root:" + "fakepass66@127.0.0.1/db",
    "-----BEGIN PRIVATE KEY-----\n" + "fakekeybody\n-----END PRIVATE KEY-----",
    "Zm" + "FrZQ" * 14,
]
MARKS = [
    "c2lnbmF0dXJlLWZha2U", "fake0123456789", "fake-opaque-value", "FAKEFAKEFAKE", "fakevalue99", "fakekeyvalue77",
    "fakecookie55", "fakeclientsecret11", "fakerefresh22", "fakecode33", "fakepass66", "fakekeybody", "FrZQFrZQ",
]  # fmt: skip


@pytest.mark.parametrize("fake", FAKES)
def test_planted_credentials_are_removed_everywhere(tmp_path: Path, fake: str) -> None:
    recorder = Recorder(tmp_path)
    with recorder.span("request", "request", new_run=True, user_message=f"see {fake} ok") as span:
        recorder.note("tool_call", "t", arguments=json.dumps({"x": fake}), result=f"r {fake}", error_message=fake)
        put(span, answer=f"it is {fake}.")
    (file,) = tmp_path.rglob("*.jsonl")
    text = file.read_text(encoding="utf-8")
    assert not [mark for mark in MARKS if mark in text]
    assert "[removed]" in text


def test_credentials_in_errors_are_not_recorded(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path)
    with pytest.raises(RuntimeError), recorder.span("request", "request", new_run=True):
        raise RuntimeError(f"failed with {JWT}")
    (file,) = tmp_path.rglob("*.jsonl")
    text = file.read_text(encoding="utf-8")
    assert "RuntimeError" in text
    assert "failed with" not in text


def test_values_of_secret_settings_are_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_MCP_SECRET", "plain words secret")
    recorder = Recorder(tmp_path)
    with recorder.span("request", "request", new_run=True, user_message="it says plain words secret here"):
        pass
    (file,) = tmp_path.rglob("*.jsonl")
    assert "plain words secret" not in file.read_text(encoding="utf-8")


def test_only_allowed_attributes_exist(tmp_path: Path) -> None:
    recorder = Recorder(tmp_path)
    for name in ("headers", "authorization", "token", "environment"):
        with pytest.raises(ValueError, match="not allowed"), recorder.span("request", "r", new_run=True) as span:
            put(span, **{name: "x"})


def test_ordinary_text_is_kept() -> None:
    text = "Patrick Mahomes (00-0033873), DEF-KC, 51 targets in weeks 9 to 12, trace " + "ab" * 16
    assert scrub(text) == text


def test_long_text_is_cut_and_says_so() -> None:
    assert scrub("word " * 20_000).endswith("more characters]")


@pytest.mark.parametrize("value", [None, "", "x", "00-" + "0" * 32 + "-" + "1" * 16 + "-01", "../../etc/passwd"])
def test_bad_traceparent(value: str | None) -> None:
    assert parse_traceparent(value) is None


def test_no_trace_file_is_tracked() -> None:
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.splitlines()  # noqa: S607
    assert not [name for name in tracked if name.startswith(("traces/", "labels/")) or name.endswith(".jsonl")]
