# Error codes

Every message ends with a `fix:` line. Keys always show as `ser.****`.

## LFS001

An adapter is used without its extra.

What happened: Code uses an adapter or helper whose extra is not installed, e.g. `EchoChatModel` without langchain-core.

Fix: Install the extra named in the message, e.g. `pip install "langchain-flagsmith[langchain]"`.

## LFS002

Bad constructor argument.

What happened: A constructor argument is wrong: the key does not start with `ser.`, the URL is not http(s), a number is out of range, or the catalog is invalid.

Fix: Fix the argument named in the message. The key is never echoed back.

## LFS003

No flags loaded after the wait_ready timeout.

What happened: `wait_ready` timed out before the first fetch worked. With `strict=True` it raises. Without it, it warns and reads use fallbacks.

Fix: Check Flagsmith is reachable, then raise the timeout or start the app after Flagsmith.

## LFS004

Flagsmith answered 401 or 403.

What happened: Flagsmith answered 401 or 403. The server key is wrong, revoked, or a client-side key.

Fix: A human sets `FLAGSMITH_SERVER_KEY` to a valid server-side key. An agent must not.

## LFS010

A tool or the kill switch has no flag.

What happened: A tool or the kill switch has no flag in Flagsmith. It cannot be turned off from the dashboard.

Fix: Create the flag (on) in Flagsmith, or rerun `starter/seed.py`.

## LFS011

A flag value failed its check.

What happened: A flag value failed its check: an unknown model, bad params JSON, or a tool flag with a bad value. The default is used for that flag only.

Fix: Fix the value in Flagsmith. The message names the flag and the rule.

## LFS012

A catalog builder raised.

What happened: A catalog builder raised, for example a missing provider package. The fallback model is used and the failure is not retried for 60 seconds.

Fix: Install the package or fix the builder. The message shows the cause.

## LFS013

A run has no identifier while experiments are on.

What happened: `experiments=True` but a run has no identifier, so it gets no variant and no experiment data.

Fix: Make `identify` return a stable user id, or an anonymous id.

## LFS020

The guard fell back after a 404, 401 or 403.

What happened: The guard saw a 404, 401 or 403 from the model and retried once on the fallback.

Fix: Check the model name in the catalog entry named in the message.

## LFS021

No refresh for 3 intervals.

What happened: No flag refresh for three intervals. Reads keep using the last flags this process has.

Fix: Check Flagsmith is reachable from this process.

## LFS030

A webhook had a bad signature.

What happened: A webhook call had a bad or missing signature and was refused. No refresh happened.

Fix: Set `webhook_secret` to the secret on the Flagsmith webhook.

## LFS031

The restart file could not be written.

What happened: The restart file could not be written. Flags still work, but a restart while Flagsmith is down uses fallbacks.

Fix: Make the `lkg_path` folder writable, or pass `lkg_path=None`.
