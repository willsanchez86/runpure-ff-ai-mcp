"""Writes the operations manifest the backend registers as persisted/mcp.json (spec section 3).

Usage: python scripts/build_manifest.py PATH          write it
       python scripts/build_manifest.py --check PATH  fail when it differs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from runpure_ff_ai_mcp.graphql_client.registry import manifest


def main() -> int:
    """Write or check the manifest."""
    arguments = sys.argv[1:]
    check = "--check" in arguments
    paths = [argument for argument in arguments if argument != "--check"]
    if len(paths) != 1:
        print(__doc__)
        return 2
    target = Path(paths[0])
    text = json.dumps(manifest(), indent=2) + "\n"
    if check:
        same = target.exists() and target.read_text(encoding="utf-8").replace("\r\n", "\n") == text
        print("manifest matches" if same else "manifest differs: run scripts/build_manifest.py")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(manifest())} operations to {target.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
