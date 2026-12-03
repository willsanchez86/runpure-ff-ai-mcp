"""Async tests run on asyncio."""

import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio only."""
    return "asyncio"
