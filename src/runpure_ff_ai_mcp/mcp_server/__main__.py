"""Starts the server on this machine."""

from __future__ import annotations

import logging
import os
import sys

import uvicorn

from ..graphql_client.client import GraphQLClient
from ..graphql_client.credentials import LocalTestAccount
from .app import build_app
from .settings import read_settings


def main() -> None:
    """Read the settings, then listen on loopback."""
    try:
        settings = read_settings()
        credentials = LocalTestAccount(
            os.environ.get("LOCAL_MCP_SECRET", ""), os.environ.get("LOCAL_MCP_TEST_USER", "")
        )
    except ValueError as problem:
        sys.exit(f"settings: {problem}")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s", stream=sys.stderr)
    logging.getLogger("runpure.mcp").setLevel(logging.INFO)
    app = build_app(settings, GraphQLClient(settings.backend_url, credentials))
    print(f"MCP server: http://{settings.host}:{settings.port}{settings.path}", file=sys.stderr)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        access_log=False,
        log_level="warning",
        server_header=False,
    )


if __name__ == "__main__":
    main()
