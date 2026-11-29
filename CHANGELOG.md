# Changelog

## 0.1.0

First release.

- Python 3.11 or newer is now required. Python 3.10 reached end of life in October 2026.
- Minimum versions are the oldest that pass the tests: `langchain-core>=1.2.9`, `langchain>=1.2.9`, `langgraph>=1.1.5`, `requests>=2.32.3`. CI runs the unit tests on these floors.
- `AgentFlags` client: no network in the constructor, background refresh, `wait_ready`, `status`, `flush`, `close`.
- `Catalog` with `Fixed` and `Open` entries. A flag value names the model. Keys stay in code.
- `RunConfig` in the `agent_flags` state key: model, params, prompt, tools, kill switch, variants, source.
- `flags.wrap(model)`: one line, no other app change. Model, settings, prompt, tool flags and kill switch apply per call. The catalog and `params` schemas are the allowlist. LFS016 when `llm_model` is set with no catalog.
- `flags.wrap_graph(graph, configurable=...)` sets an app's own `configurable` values per run from flags. On LangGraph Server the logged-in user wins over a caller's `user_id`.
- With every tool off, `flags.wrap` sends no tool settings, and the model answers in text. A `tool_choice` that forces an off tool is dropped. OpenAI rejects both shapes, so before this the call failed.
- The traits `langgraph_node` and `agent_name` always come from LangGraph. A caller's trait of the same name cannot pass as another agent.
- `flags.middleware()` for `create_agent`.
- LangGraph hooks: `flags.node`, `flags.route_if_disabled`, `flags.tool_guard`, `flags.atool_guard`, `flags.model`, `flags.allowed_tools`.
- Segments, percentage splits and tool flags (`tool_<name>`).
- Experiments: exposures, `llm_tokens`, `llm_latency_ms`, `flags.track_feedback`.
- Webhook refresh with `flags.handle_webhook`.
- Restart file (last known good flags), usage counts, `EchoChatModel` test helper.
- Error codes LFS001 to LFS031 with `fix:` lines, in `docs/errors.md`. LFS005 warns on plain http, LFS014 on two tools sharing a flag, LFS015 on an `agent_flags` copy failing its signature.
- Upgrading drops the flags saved in in-flight checkpoints once (LFS015 "unsealed"). Those runs then read fresh flags.
- Starter stack: `./start.sh` runs self-hosted Flagsmith, a seed job and two example agents.
- `starter/flip.py` flips a flag from the terminal.
- Extras: `agent`, `langgraph`, `langchain`.
- `py.typed` ships in the wheel and sdist, so `Typing :: Typed` holds.
- The sdist omits `examples/`, `starter/`, `uv.lock`, Docker files, `.github/`, `.env*`, `.flagsmith/`.
- Kill switch: `agent_enabled` is checked at run start. Turning it off for the environment stops runs in flight before their next model or tool call. `route_if_disabled` still ends the graph early.
- `agent_flags` in run state is signed. An edited copy is ignored and fresh flags are read.
- LFS010 fires only for `agent_enabled` and expected tool flags. A deleted value flag uses its default silently.
- The restart file has a size cap and a keyed checksum. The user id stays in graph state, because experiments and resumed runs need it. Traits are kept only when experiments are on.
- `flags.wrap` reports a call that fell back after a 404, 401 or 403 as a fallback. Before this it counted as an experiment exposure for a variant the user never got.
- LFS016 is in the error code list and its test, like every other code.
- README links are absolute, so they work on PyPI. Build needs `hatchling>=1.27` for the SPDX `license` field.
