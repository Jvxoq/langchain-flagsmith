# Deploy Flagsmith on Render with Neon

You need a Render account and a Neon account. Nothing here deploys by itself.

1. In Neon, create a project and a database. Copy the connection string. It ends in `?sslmode=require`.
   The Render service does not migrate on boot, so create the tables once from your laptop:

   ```
   docker run --rm -e DATABASE_URL='<neon string>' flagsmith/flagsmith:2.295.2 migrate
   ```

   Run the same command again whenever you change the image tag in `render.yaml`.
2. Push this repo to GitHub. In Render, choose New, then Blueprint. Pick this repo and set the Blueprint path to `deploy/render.yaml`.
3. When Render asks, paste the Neon string into `DATABASE_URL`. Leave `FLAGSMITH_DOMAIN` empty for now. Apply.
4. Wait for the first boot. The free plan sleeps after 15 minutes idle.
5. Copy the service host, e.g. `my-flagsmith.onrender.com`. Set `FLAGSMITH_DOMAIN` to that host with no `https://`. Optionally set `DJANGO_ALLOWED_HOSTS` to it too.
6. Seed the remote Flagsmith from a fresh clone of this repo, not your working copy. The seed overwrites `.flagsmith/keys.env`, and your local stack needs the local keys. Use Talk-to-Web's Render URL as the webhook target:

   ```
   FLAGSMITH_URL=https://<service>.onrender.com \
   WEBHOOK_BASE_URL=https://<talk-to-web>.onrender.com \
   uv run --with requests python starter/seed.py
   ```

   Without `WEBHOOK_BASE_URL`, the seed points webhooks at the two local example agents. A sleeping service can take about a minute to answer the first call. The seed waits up to 2 minutes.
7. Seed writes `.flagsmith/keys.env`. In Talk-to-Web's Render env vars, set:
   - `FLAGSMITH_SERVER_KEY`: the same value from `keys.env`.
   - `FLAGSMITH_WEBHOOK_SECRET`: the same value from `keys.env`.
   - `FLAGSMITH_API_URL`: `https://<service>.onrender.com/api/v1/`

   Do not paste the admin token or admin password there. Keep `keys.env` private.
8. After seeding, set `ALLOW_REGISTRATION_WITHOUT_INVITE` to `false` in the Flagsmith service so nobody else can sign up.
