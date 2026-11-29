# Flagsmith notes

- **Flag**: a name, on/off state and optional value. An **environment** (e.g. Development) holds each flag's state.
- **Segment**: users grouped by traits (e.g. role = beta). A **segment override** gives them their own value.
- **Multivariate flag**: splits users into variants by percentage.
- **Prerequisite**: flag B needs flag A on, else B uses its default.
- **Server key** (`ser.xxx`): server code only. Never put it in a browser.
- **Webhook**: tells a service a flag changed, so it skips polling.
- **Identity**: a user. **Traits**: facts like role or plan.
- **Experiments**: compare variants. Events go to a warehouse, here Postgres.
