# Error codes

Every message ends with a `fix:` line. Keys show as `ser.****`.

| Code | Message and cause | Fix |
|---|---|---|
| LFS001 | Adapter used without its extra, e.g. `EchoChatModel` without langchain-core. | Install the named extra, e.g. `pip install "langchain-flagsmith[langchain]"`. |
| LFS002 | Bad constructor argument: key lacks `ser.`, URL not http(s), number out of range, or invalid catalog. | Fix the named argument. The key is never echoed. |
| LFS003 | No flags loaded after the `wait_ready` timeout. `strict=True` raises. Otherwise it warns and reads use fallbacks. | Check Flagsmith is reachable. Raise the timeout or start the app after Flagsmith. |
| LFS004 | Flagsmith answered 401 or 403: server key wrong, revoked, or client-side. | A human sets `FLAGSMITH_SERVER_KEY` to a valid server key. An agent must not. |
| LFS005 | `api_url` uses plain `http://` for a remote host, so the key travels unencrypted. Local hosts are exempt: localhost, private IPs, one-word Docker names, `.localhost`, `.local`, `.test`, `.internal`. | Use `https://` for a Flagsmith server outside this machine or private network. |
| LFS010 | `agent_enabled` or a tool flag from `expect_tools` has no flag, so the dashboard cannot turn it off. A missing value flag such as `llm_model` does not warn. It uses its default. | Create the flag (on) in Flagsmith, or rerun `starter/seed.py`. |
| LFS011 | A flag value failed its check: unknown model, bad params JSON, or bad tool flag value. The default is used for that flag only. | Fix the value in Flagsmith. The message names the flag and rule. |
| LFS012 | A catalog builder raised, e.g. a missing provider package. The fallback model is used. No retry for 60 seconds. | Install the package or fix the builder. The message shows the cause. |
| LFS013 | `experiments=True` but a run has no identifier, so it gets no variant or experiment data. | Make `identify` return a stable user id or anonymous id. |
| LFS014 | Two tool names give one flag, e.g. `web-search` and `Web_Search` both use `tool_web_search`. One switch turns off both. | Rename the tools so each gets its own flag. |
| LFS015 | The `agent_flags` copy in run state was ignored: it has no signature (an older version or app code wrote it), it has a wrong signature (a client or tool changed it), or the signature is valid but the values do not fit this version. The call read fresh flags with no user identity. | Let `flags.node` or `flags.middleware()` write `agent_flags`. Never take it from client input. After an upgrade, old checkpoints trigger this once. |
| LFS016 | `llm_model` is set, but `AgentFlags` has no catalog. `flags.wrap()` keeps the dev's own model, so a flag can never point the agent at a model the code did not list. | Pass `catalog=Catalog(...)` to `AgentFlags`. |
| LFS020 | The model returned 404, 401 or 403. The guard retried once on the fallback. | Check the model name in the catalog entry named in the message. |
| LFS021 | No flag refresh for three intervals. Reads use the last flags this process has. | Check Flagsmith is reachable from this process. |
| LFS030 | A webhook had a bad or missing signature and was refused. No refresh happened. | Set `webhook_secret` to the secret on the Flagsmith webhook. |
| LFS031 | The restart file could not be written. Flags still work, but a restart while Flagsmith is down uses fallbacks. | Make the `lkg_path` folder writable, or pass `lkg_path=None`. |
