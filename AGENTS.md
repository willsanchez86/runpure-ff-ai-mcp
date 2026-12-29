# Rules for agents in this repo

1. Build only what a PRD and spec on `runpure-ff-planning` `main` describe. Never copy planning documents here; link to them. This repo implements `specs/ff-mcp-and-agent-spec.md`.
2. Every pull request fills in `Implements:` with the PRD, spec and ADR paths it carries out.
3. Before an ADR's first implementing code merges, its planning-repo file must have an **Implementation started** line.
4. Never commit with `--no-verify`. Never push to `main`; open a pull request.
5. This repository is public. Never commit traces, labels, `.env` files, credentials or real account identifiers (spec §1, §7).
6. Before finishing, run `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyright` and `uv run pytest`. Pyright is strict for the product code, the tests and the scripts; don't exclude any of them.
7. When behavior changes, update the planning spec in the same change set.
