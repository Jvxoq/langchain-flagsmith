# Known limitations

These are not built in 0.1.0. Each one is future work if the package continues.

| Limit | What happens today | Work-around |
|---|---|---|
| Python 3.10 async loses `configurable` in middleware | On Python 3.10, LangGraph cannot read the run config inside async code. So `await agent.ainvoke(..., config={"configurable": {"user_id": ...}})` reaches the flags with no user, and the run gets the default flags. | Pass the user as `context={"user_id": ..., "traits": {...}}`, or use Python 3.11+. |
| `wrap_graph` sets only `configurable` | A flag cannot set `recursion_limit` or another top-level run config key. The graph keeps its own value. | Set it in code, or read a `configurable` value in the graph. |
| Prompt flag only replaces | `system_prompt` replaces the call's first system message. There is no "add to the prompt" mode. A call with no system message gets no prompt added. | Give the agent a system prompt in code, so the flag has one to replace. |
| No sync, init or custom-flag helpers | There is no command that creates flags from code, no `init` helper and no `flags.value(name)` for the app's own flags. | Create flags with `starter/seed.py` or the dashboard. Read other flags with the Flagsmith SDK. |
| No fallback retry on `flags.wrap` streams | `flags.wrap` retries once on the catalog fallback after a 404, 401 or 403 (LFS020) on every entry point except `stream` and `astream`. | Use `invoke` where the retry matters, or the middleware. |
| `wrap_graph` does not see `context` | `flags.wrap_graph` reads the logged-in server user, then `configurable.user_id`. It does not see the runtime `context`, because the graph has not built it yet. `flags.wrap` sees all three. | Pass `user_id` in `configurable`. |
| Configurable models are thinner | With `init_chat_model(..., configurable_fields=...)`, `flags.wrap` has no fallback retry, sends no experiment events and gives no LFS016 warning. The inner model's trace can show a call to an off tool. The app never gets that call, so the tool never runs. | Use a plain chat model with a catalog. |
| No `flagsmith.*` trace metadata in `flags.wrap` | The middleware and `flags.model` add `flagsmith.*` keys to the trace. `flags.wrap` does not. Its trace shows the flagged model name and settings instead. | Use the middleware when you filter traces by these keys. |
| No `llm_error` metric from `flags.wrap` | Each `flags.wrap` call counts as its own run. A failed call cannot start an exposure, so it sends no `llm_error`. | Use the middleware when error rate per variant matters. |
| Node and agent segments need a user | Traits `langgraph_node` and `agent_name` only count when the run has a user id. An anonymous run gets the environment values. | Pass a user id, or an anonymous id from a cookie. |
| Mid-run stop follows the environment switch only | A run starts with the user's flags, so a segment can turn the agent off at start. Mid-run, `flags.tool_guard` and the stop check re-read only the environment `agent_enabled`. A segment-level kill switch applies from the next run. Traits are not kept in the run state, on purpose. | Turn `agent_enabled` off for the environment to stop runs now. |
| No flag for model fallbacks | A flag cannot turn off a `with_fallbacks` backup model. | Change the chain in code. |
