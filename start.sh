#!/usr/bin/env bash
# Start the starter stack and wait for the seed job to finish (up to 180 s).
set -u
cd "$(dirname "$0")"
rm -f .flagsmith/READY.txt
docker compose up -d || { echo "docker compose up failed" >&2; exit 1; }
for _ in $(seq 1 90); do
  if [ -f .flagsmith/READY.txt ]; then
    # The agents were created before the seed job wrote keys.env, so recreate them to read it.
    docker compose up -d --force-recreate agent graph-agent >/dev/null 2>&1 || exit 1
    for _ in $(seq 1 30); do
      curl -sf localhost:8080/health >/dev/null && curl -sf localhost:8081/health >/dev/null && break
      sleep 2
    done
    for port in 8080 8081; do   # the first call starts the flag client
      curl -s localhost:$port/ask --data-urlencode "q=warm up" >/dev/null
    done
    sleep 2
    cat .flagsmith/READY.txt
    exit 0
  fi
  sleep 2
done
echo "READY.txt did not appear within 180s. Last seed log lines:" >&2
docker compose logs seed --tail 30
exit 1
