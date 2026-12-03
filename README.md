# runpure-ff-ai-mcp

An MCP server and an agent for Runpure FF: NFL players, stats, injury and depth-chart history, and one person's watch list.

```
person -> agent (Claude) -> MCP server (7 tools) -> GraphQL backend -> MySQL
```

The server has no model and no database driver. It calls the [backend](https://github.com/willsanchez86/runpure-ff-backend) with a fixed set of registered GraphQL operations. The agent reaches data only through the server.

## What works today

| Part | State |
|---|---|
| Seven tools, checked against the real backend on real NFL data | Works |
| The same over a local network port | Works on the one machine tried. Replies are sent in chunks, because replies with a length arrived broken there; the cause is not known |
| Agent: approval rules, limits, outcome reports | Tested with a scripted model |
| Agent with a real Claude model | **Not run yet** |
| Trace files and the labeling notebook | Works. The notebook's code is tested without Jupyter |
| Sign-in for real users | **Not built.** One local test account only |

Development only. Don't put this server on a public network: it accepts anyone who can reach it.

## Tools

| Tool | What it does |
|---|---|
| `find_players` | Find players and team defenses |
| `player_stats` | Regular-season stats by week or added up |
| `get_watch_list` | Read the list |
| `watch_list_changes` | Injury and depth-chart changes for the list |
| `add_to_watch_list` | Add 1 to 50 entries |
| `remove_from_watch_list` | Remove 1 to 50 entries |
| `clear_watch_list` | Remove every entry |

## Approval

The agent collects every change from one message before any runs. It asks once for the whole plan when that plan removes anything, clears the list, or adds more than one entry. Only `yes` or `y` approves. Adding one entry needs no approval.

After a yes, the agent reads the list again. If it changed in a way that matters, nothing runs and it says what changed. **This is not a lock:** an entry that another program adds just before an approved clear is still removed, without being shown.

**This is enforced by the agent, not by the server.** Another AI client decides for itself whether to ask first. The server tells it to ask, but can't make it.

## Limits

- No fantasy points, news, scores, projections or predictions.
- Injury history compares weekly reports; changes inside a week aren't kept. Depth charts start 2026-03-22. Missing data is reported as unknown.
- Team defenses have no injury or depth-chart history.
- `watch_list_changes` returns about 30,000 characters at most and names the players it left out.
- The agent stops a request at 10 model calls, 20 tool calls, 120 seconds, 60,000 tokens or 100 planned entries. Tokens are estimated before each model call, so one call can still pass that limit. A change in progress is never cut off, and the list is always read back after changes. The server allows 60 requests a minute. These numbers are provisional.

## Set up

Needs Python 3.13, [uv](https://docs.astral.sh/uv/) and the backend running locally.

1. `uv sync --locked --group dev`
2. Make one secret of at least 32 random bytes: `python -c "import secrets; print(secrets.token_hex(32))"`
3. Give the backend and the server the same `LOCAL_MCP_SECRET` and `LOCAL_MCP_TEST_USER` (an existing test account that isn't an operator). Give the backend `LOCAL_MCP_IDENTITY=true`.
4. Start the server: `uv run runpure-mcp-server`
5. In another terminal, set `ANTHROPIC_API_KEY` and `RUNPURE_AGENT_MODEL` (a Claude model ID), then: `uv run runpure-agent`

| Setting | Default |
|---|---|
| `RUNPURE_BACKEND_URL` | `http://127.0.0.1:4000/graphql` |
| `RUNPURE_MCP_HOST`, `RUNPURE_MCP_PORT`, `RUNPURE_MCP_PATH` | `127.0.0.1`, `8190`, `/mcp-server` |
| `RUNPURE_MCP_URL` | `http://127.0.0.1:8190/mcp-server` |
| `RUNPURE_TRACE_FOLDER` | `traces` |
| `RUNPURE_REFERENCE_DATE` | today, US Eastern |
| `RUNPURE_AGENT_EFFORT`, `RUNPURE_RUN_LABEL` | not set |

## Test

- `uv run pytest` runs everything that needs no backend.
- `uv run ruff check .` and `uv run pyright` check style and types, in the tests too.
- `python scripts/build_manifest.py PATH_TO_BACKEND/persisted/mcp.json` registers changed operations with the backend.

## Traces

Each agent request writes `traces/<date>/<trace id>.jsonl`: model calls, tool calls with arguments and results, GraphQL calls, approvals and the outcome. Text is cleaned of anything that looks like a credential. Traces hold what you typed and what the tools returned. They stay on your computer: Git ignores them, and nothing deletes them for you. If a trace can't be saved, the agent says so; the result of the request doesn't change.

Read and label them in `notebooks/label_traces.ipynb` (`uv sync --group notebook`).
