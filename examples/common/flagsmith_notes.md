# Flagsmith notes

Flagsmith is a feature flag service. A flag has a name, an on/off state and an optional value.
An environment (for example Development) holds the state of every flag.
A segment is a group of users picked by traits, for example role = beta. A segment override gives that group its own value.
A multivariate flag splits users between variants by percentage. Each variant has a key.
A prerequisite makes one flag depend on another. If the other flag is off, the flag falls back to its default.
The server key (ser.xxx) is for server code. The client key is public. Never put the server key in a browser.
Webhooks tell a service when a flag changes, so it can refresh at once instead of waiting for polling.
Identities are users. Traits are facts about a user, such as role or plan. Flagsmith matches segments from traits.
Experiments compare variants and need events stored in a data warehouse. Here the warehouse is Postgres.
