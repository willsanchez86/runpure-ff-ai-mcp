"""Fails when a raw trace, a label file or a settings file is tracked by Git (spec section 7, MA-16)."""

from __future__ import annotations

import subprocess
import sys


def main() -> int:
    """List what must not be tracked."""
    result = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)  # noqa: S607
    bad = [
        name
        for name in result.stdout.splitlines()
        if name.startswith(("traces/", "labels/"))
        or name.endswith(".jsonl")
        or (name.split("/")[-1].startswith(".env") and name != ".env.example")
    ]
    for name in bad:
        print(f"must not be tracked: {name}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
