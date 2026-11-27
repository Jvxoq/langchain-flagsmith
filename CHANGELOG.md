# Changelog

## 0.1.0

First release.

- `AgentFlags` client: no network call in the constructor, background refresh, `wait_ready`, `status`, `flush`, `close`.
- `Catalog` with `Fixed` and `Open` entries. A flag value picks the model by name. Keys stay in code.
- `RunConfig` in the `agent_flags` state key: model, params, prompt, tools, kill switch, variants, source.
- `flags.middleware()` for `create_agent`.
- LangGraph hooks: `flags.node`, `flags.route_if_disabled`, `flags.tool_guard`, `flags.atool_guard`, `flags.model`, `flags.allowed_tools`.
- Segments, percentage splits and tool flags (`tool_<name>`).
- Experiments: exposures, `llm_tokens`, `llm_latency_ms` and `flags.track_feedback`.
- Webhook refresh with `flags.handle_webhook`.
- Restart file (last known good flags), usage counts, and test helpers (`EchoChatModel`).
- Error codes LFS001 to LFS031, each with a `fix:` line, in `docs/errors.md`.
- Starter stack: `./start.sh` runs self-hosted Flagsmith, a seed job and two example agents.
- `starter/flip.py` to flip a flag from the terminal.
- `examples/simulate.py` for the `system_prompt` experiment.
- Extras: `agent`, `langgraph`, `langchain`.
