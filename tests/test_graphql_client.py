"""Calls by hash, clear failures, no repeated writes (spec sections 3 and 4.2)."""

from __future__ import annotations

import json
import time

import httpx2
import jwt
import pytest

from runpure_ff_ai_mcp.graphql_client.client import BackendError, CallLog
from runpure_ff_ai_mcp.graphql_client.credentials import LocalTestAccount
from runpure_ff_ai_mcp.graphql_client.registry import OPERATIONS, manifest

from .fakes import SECRET, FakeBackend


def test_manifest_holds_exactly_the_eight_operations() -> None:
    assert len(manifest()) == 8
    assert all(key.startswith("sha256:") and "\r" not in document for key, document in manifest().items())
    assert sum(operation.is_write for operation in OPERATIONS.values()) == 3


async def failure(backend: FakeBackend, name: str) -> BackendError:
    variables = {"playerIds": ["a"]} if name.startswith(("Add", "Remove")) else {}
    with pytest.raises(BackendError) as caught:
        await backend.client().run(name, variables, CallLog())
    return caught.value


@pytest.mark.anyio
async def test_error_inside_http_200_keeps_the_code() -> None:
    backend = FakeBackend()
    backend.fail["WatchList"] = "ACCOUNT_REQUIRED"
    assert (await failure(backend, "WatchList")).code == "ACCOUNT_REQUIRED"


@pytest.mark.anyio
async def test_internal_error_text_is_not_passed_on() -> None:
    backend = FakeBackend()
    backend.fail["WatchList"] = httpx2.Response(200, json={"errors": [{"message": "SELECT secret FROM users"}]})
    error = await failure(backend, "WatchList")
    assert (error.code, str(error)) == ("BACKEND_ERROR", "the backend failed")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("response", "code"),
    [
        (httpx2.Response(401, json={"error": "invalid token"}), "SIGN_IN_FAILED"),
        (httpx2.Response(429, text="slow down"), "RATE_LIMITED"),
        (httpx2.Response(500, json={"error": "internal"}), "BACKEND_ERROR"),
        (httpx2.Response(200, text="not json"), "BAD_REPLY"),
        (httpx2.Response(200, json=[1]), "BAD_REPLY"),
        (httpx2.Response(200, json={"data": {}}), "BAD_REPLY"),
        (httpx2.Response(200, json={"data": {"watchList": [{"playerId": 5}]}}), "BAD_REPLY"),
        (httpx2.Response(200, content=b" " * (4 * 1024 * 1024 + 1)), "BAD_REPLY"),
    ],
)
async def test_bad_replies(response: httpx2.Response, code: str) -> None:
    backend = FakeBackend()
    backend.fail["WatchList"] = response
    assert (await failure(backend, "WatchList")).code == code


@pytest.mark.anyio
async def test_a_read_is_tried_once_more_and_a_write_never() -> None:
    backend = FakeBackend(["a"])
    backend.fail["WatchList"] = [httpx2.ReadTimeout("slow")]
    log = CallLog()
    assert len(await backend.client().run("WatchList", {}, log)) == 1
    assert [call.outcome for call in log.calls] == ["TIMEOUT", "ok"]

    backend.fail["AddToWatchList"] = [httpx2.ReadTimeout("slow")]
    error = await failure(backend, "AddToWatchList")
    assert error.maybe_applied
    assert backend.names().count("AddToWatchList") == 1


def test_local_token_is_short_lived_and_the_secret_is_hidden() -> None:
    account = LocalTestAccount(SECRET, "test-user")
    claims = jwt.decode(account.bearer_token(), SECRET, algorithms=["HS256"], audience="runpure-ff-backend")
    assert claims["sub"] == "test-user"
    assert claims["iss"] == "runpure-local-dev"
    assert claims["exp"] - claims["iat"] <= 300
    assert claims["exp"] > time.time()
    assert SECRET not in repr(account)
    with pytest.raises(ValueError, match="32 bytes"):
        LocalTestAccount("short", "test-user")
    with pytest.raises(ValueError, match="test account"):
        LocalTestAccount(SECRET, "")


def test_the_manifest_is_json() -> None:
    assert json.loads(json.dumps(manifest())) == manifest()
