"""Thin Flagsmith Management API client (plain `requests`, no prompts).

Every method notes the endpoint it calls. seed.py and flip.py share this file.
Auth: `Authorization: Token <key>` where key comes from signup or login.
"""

from __future__ import annotations

import re
import time

import requests


def _slug(v: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", v).strip("_") or "variant"


class FlagsmithApiError(RuntimeError):
    pass


class Api:
    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 30.0):
        self.base = base_url.rstrip("/")
        self.http = requests.Session()
        self.timeout = timeout
        self.token: str | None = None

    # ---- plumbing -------------------------------------------------------
    def _req(self, method: str, path: str, ok=(200, 201, 202, 204), **kw):
        headers = kw.pop("headers", {})
        if self.token:
            headers["Authorization"] = f"Token {self.token}"
        r = self.http.request(
            method, f"{self.base}{path}", headers=headers, timeout=self.timeout, **kw
        )
        if r.status_code not in ok:
            raise FlagsmithApiError(f"{method} {path} -> {r.status_code} {r.text[:400]}")
        return r.json() if r.content and "json" in r.headers.get("content-type", "") else r.text

    def _results(self, data):
        return data["results"] if isinstance(data, dict) and "results" in data else data

    def wait_healthy(self, seconds: int = 120) -> None:
        """GET /health returns 200 once DB and migrations are fine."""
        end = time.time() + seconds
        while time.time() < end:
            try:
                if self.http.get(f"{self.base}/health", timeout=5).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise FlagsmithApiError("Flagsmith did not become healthy")

    # ---- auth (S0.3) -----------------------------------------------------
    def sign_up_or_login(self, email: str, password: str) -> str:
        """POST /api/v1/auth/users/ (open signup, first user is admin),
        else POST /api/v1/auth/login/. Returns the admin API token."""
        r = self.http.post(
            f"{self.base}/api/v1/auth/users/",
            json={
                "email": email,
                "first_name": "Admin",
                "last_name": "User",
                "password": password,
                "re_password": password,
            },
            timeout=self.timeout,
        )
        if r.status_code == 201:
            self.token = r.json()["key"]
        else:
            signup = f"signup {r.status_code} {r.text[:200]}"
            r = self.http.post(
                f"{self.base}/api/v1/auth/login/",
                json={"email": email, "password": password},
                timeout=self.timeout,
            )
            if r.status_code != 200:
                raise FlagsmithApiError(f"{signup}; login {r.status_code} {r.text[:200]}")
            self.token = r.json()["key"]
        return self.token

    # ---- org / project / env ---------------------------------------------
    def get_or_create_org(self, name: str) -> dict:
        """GET/POST /api/v1/organisations/"""
        for o in self._results(self._req("GET", "/api/v1/organisations/")):
            if o["name"] == name:
                return o
        return self._req("POST", "/api/v1/organisations/", json={"name": name})

    def get_or_create_project(self, org_id: int, name: str) -> dict:
        """GET/POST /api/v1/projects/"""
        for p in self._results(
            self._req("GET", "/api/v1/projects/", params={"organisation": org_id})
        ):
            if p["name"] == name:
                return p
        return self._req("POST", "/api/v1/projects/", json={"name": name, "organisation": org_id})

    def get_or_create_env(self, project_id: int, name: str) -> dict:
        """GET/POST /api/v1/environments/  (returns id and api_key, the client key)"""
        for e in self._results(
            self._req("GET", "/api/v1/environments/", params={"project": project_id})
        ):
            if e["name"] == name:
                return e
        return self._req(
            "POST", "/api/v1/environments/", json={"name": name, "project": project_id}
        )

    def get_or_create_server_key(self, env_api_key: str, name: str = "seed") -> str:
        """POST /api/v1/environments/{env_api_key}/api-keys/ -> {key: 'ser....'}.
        The key is shown only at creation, so an existing one is reused only if we saved it."""
        return self._req(
            "POST", f"/api/v1/environments/{env_api_key}/api-keys/", json={"name": name}
        )["key"]

    def server_key_works(self, key: str) -> bool:
        """GET /api/v1/environment-document/ with X-Environment-Key -> 200 if the key is valid."""
        try:
            r = self.http.get(
                self.base + "/api/v1/environment-document/",
                headers={"X-Environment-Key": key},
                timeout=10,
            )
        except requests.RequestException:
            return False
        return r.status_code == 200

    # ---- tags ---------------------------------------------------------------
    def get_or_create_tag(
        self, project_id: int, label: str, permanent: bool = False, color: str = "#6837FC"
    ) -> dict:
        """GET/POST /api/v1/projects/{project_id}/tags/   (is_permanent field)"""
        for t in self._results(self._req("GET", f"/api/v1/projects/{project_id}/tags/")):
            if t["label"] == label:
                return t
        return self._req(
            "POST",
            f"/api/v1/projects/{project_id}/tags/",
            json={"label": label, "color": color, "is_permanent": permanent},
        )

    # ---- features -----------------------------------------------------------
    def list_features(self, project_id: int) -> dict[str, dict]:
        """GET /api/v1/projects/{project_id}/features/?page_size=200"""
        data = self._req(
            "GET", f"/api/v1/projects/{project_id}/features/", params={"page_size": 200}
        )
        return {f["name"]: f for f in self._results(data)}

    def get_or_create_feature(
        self,
        project_id: int,
        name: str,
        *,
        value: str | None = None,
        enabled: bool = True,
        tags=(),
        variants=None,
        server_only: bool = True,
        existing: dict[str, dict] | None = None,
    ) -> dict:
        """POST /api/v1/projects/{project_id}/features/
        variants: list of (value, percentage) -> makes the flag MULTIVARIATE.
        `initial_value` and `default_enabled` apply to every environment at creation.
        existing: the map from list_features, to skip one GET per flag."""
        if existing is None:
            existing = self.list_features(project_id)
        found = existing.get(name)
        if found:
            return found
        body = {
            "name": name,
            "default_enabled": enabled,
            "initial_value": value,
            "tags": list(tags),
            "is_server_key_only": server_only,
            "type": "MULTIVARIATE" if variants else "STANDARD",
        }
        # Each variant is (key, value, pct), or (value, pct) when the key is the value's slug.
        specs = [v if len(v) == 3 else (_slug(v[0]), v[0], v[1]) for v in variants or ()]
        if specs:
            body["multivariate_options"] = [
                {"type": "unicode", "string_value": v, "default_percentage_allocation": pct}
                for _, v, pct in specs
            ]
        feat = self._req("POST", f"/api/v1/projects/{project_id}/features/", json=body)
        keys = {v: k for k, v, _ in specs}
        updated = []
        for opt in feat.get("multivariate_options", []):
            key = keys.get(opt["string_value"], _slug(opt["string_value"]))
            updated.append(self.set_variant_key(project_id, feat["id"], opt["id"], key))
        if updated:
            feat["multivariate_options"] = updated
        return feat

    def set_variant_key(self, project_id: int, feature_id: int, option_id: int, key: str) -> dict:
        """GET then PUT /api/v1/projects/{pid}/features/{fid}/mv-options/{option_id}/
        with the full body.
        Nested `multivariate_options` on feature create leaves `key` null, and the SDK
        then returns variant=None for that option (no exposure is sent).
        PATCH with only `key` is a server 500, so send every field."""
        path = f"/api/v1/projects/{project_id}/features/{feature_id}/mv-options/{option_id}/"
        cur = self._req("GET", path)
        body = {
            k: cur[k]
            for k in (
                "type",
                "string_value",
                "integer_value",
                "boolean_value",
                "default_percentage_allocation",
            )
        }
        body.update(key=key, feature=feature_id)
        return self._req("PUT", path, json=body)

    # ---- feature states (per environment) -------------------------------------
    def get_env_state(self, env_api_key: str, feature_id: int) -> dict:
        """GET /api/v1/environments/{key}/featurestates/?feature={id}"""
        res = self._results(
            self._req(
                "GET",
                f"/api/v1/environments/{env_api_key}/featurestates/",
                params={"feature": feature_id},
            )
        )
        return res[0]

    def set_env_state(
        self,
        env_api_key: str,
        feature_id: int,
        *,
        enabled: bool | None = None,
        value: str | None = None,
        mv: list[tuple[int, float]] | None = None,
    ) -> dict:
        """PATCH /api/v1/environments/{key}/featurestates/{id}/
        mv: list of (multivariate_option_id, percentage)."""
        st = self.get_env_state(env_api_key, feature_id)
        body: dict = {}
        if enabled is not None:
            body["enabled"] = enabled
        if value is not None:
            body["feature_state_value"] = (
                value  # flat string on PATCH (a {type,string_value} object is rejected)
            )
        if mv is not None:
            body["multivariate_feature_state_values"] = [
                {"multivariate_feature_option": oid, "percentage_allocation": pct}
                for oid, pct in mv
            ]
        return self._req(
            "PATCH", f"/api/v1/environments/{env_api_key}/featurestates/{st['id']}/", json=body
        )

    # ---- segments -----------------------------------------------------------------
    def get_or_create_segment(
        self, project_id: int, name: str, prop: str, value: str, op: str = "EQUAL"
    ) -> dict:
        """GET/POST /api/v1/projects/{project_id}/segments/"""
        for s in self._results(self._req("GET", f"/api/v1/projects/{project_id}/segments/")):
            if s["name"] == name:
                return s
        rules = [
            {
                "type": "ALL",
                "rules": [
                    {
                        "type": "ANY",
                        "conditions": [{"operator": op, "property": prop, "value": value}],
                    }
                ],
            }
        ]
        return self._req(
            "POST",
            f"/api/v1/projects/{project_id}/segments/",
            json={"name": name, "project": project_id, "rules": rules},
        )

    def list_feature_segments(self, env_id: int, feature_id: int) -> list[dict]:
        """GET /api/v1/features/feature-segments/?environment={env_id}&feature={fid}
        Each row: id, segment, priority, segment_name, is_system_segment
        (prerequisites are system segments)."""
        return self._results(
            self._req(
                "GET",
                "/api/v1/features/feature-segments/",
                params={"environment": env_id, "feature": feature_id, "page_size": 200},
            )
        )

    def delete_feature_segment(self, feature_segment_id: int) -> None:
        """DELETE /api/v1/features/feature-segments/{id}/  (removes a segment override)"""
        self._req("DELETE", f"/api/v1/features/feature-segments/{feature_segment_id}/")

    def set_segment_override(
        self,
        env_api_key: str,
        feature_id: int,
        segment_id: int,
        *,
        value: str,
        enabled: bool = True,
        priority: int = 1,
    ) -> dict:
        """POST /api/v1/environments/{key}/features/{feature_id}/create-segment-override/
        priority 1 keeps a prerequisite (priority 0) winning over the override (S0.6)."""
        return self._req(
            "POST",
            f"/api/v1/environments/{env_api_key}/features/{feature_id}/create-segment-override/",
            json={
                "enabled": enabled,
                "feature_state_value": {"type": "unicode", "string_value": value},
                "feature_segment": {"segment": segment_id, "priority": priority},
            },
        )

    # ---- prerequisites (S0.6) -------------------------------------------------------
    def add_prerequisite(self, env_api_key: str, feature_id: int, prerequisite_id: int) -> dict:
        """POST /api/v1/environments/{key}/features/{feature_id}/dependencies/{prerequisite_id}/"""
        return self._req(
            "POST",
            f"/api/v1/environments/{env_api_key}/features/{feature_id}/dependencies/{prerequisite_id}/",
            ok=(200, 201, 204),
        )

    # ---- webhooks (S0.4) -----------------------------------------------------------
    def list_webhooks(self, env_api_key: str) -> list[dict]:
        """GET /api/v1/environments/{key}/webhooks/"""
        return self._results(self._req("GET", f"/api/v1/environments/{env_api_key}/webhooks/"))

    def get_or_create_webhook(
        self, env_api_key: str, url: str, secret: str, *, existing: list[dict] | None = None
    ) -> dict:
        """GET/POST /api/v1/environments/{key}/webhooks/ (feature-change webhook, signed)
        existing: the list from list_webhooks, to skip one GET per webhook."""
        if existing is None:
            existing = self.list_webhooks(env_api_key)
        for w in existing:
            if w["url"] == url:
                if (
                    w.get("secret") != secret
                ):  # keep the secret in keys.env and on the webhook equal
                    w = self._req(
                        "PATCH",
                        f"/api/v1/environments/{env_api_key}/webhooks/{w['id']}/",
                        json={"secret": secret},
                    )
                return w
        return self._req(
            "POST",
            f"/api/v1/environments/{env_api_key}/webhooks/",
            json={"url": url, "enabled": True, "secret": secret},
        )

    # ---- experiments (S0.2 / S0.9) ----------------------------------------------------
    def enable_flagsmith_database_warehouse(self, env_api_key: str) -> dict:
        """POST /api/v1/environments/{key}/warehouse-connections/
        {"warehouse_type": "postgres", "config": {"source": "flagsmith_database"}}
        = the dashboard's "Flagsmith database" card. Events then go to POST /api/v1/events/.
        (warehouse_type "flagsmith" is the Cloud-only managed warehouse.
        It does NOT accept SDK events here.)"""
        for c in self._results(
            self._req("GET", f"/api/v1/environments/{env_api_key}/warehouse-connections/")
        ):
            if (
                c["warehouse_type"] == "postgres"
                and (c.get("config") or {}).get("source") == "flagsmith_database"
            ):
                return c
            self._req(
                "DELETE", f"/api/v1/environments/{env_api_key}/warehouse-connections/{c['id']}/"
            )
        return self._req(
            "POST",
            f"/api/v1/environments/{env_api_key}/warehouse-connections/",
            json={"warehouse_type": "postgres", "config": {"source": "flagsmith_database"}},
        )

    def list_metrics(self, env_api_key: str) -> list[dict]:
        """GET /api/v1/environments/{key}/experiment-metrics/"""
        return self._results(
            self._req("GET", f"/api/v1/environments/{env_api_key}/experiment-metrics/")
        )

    def create_metric(
        self,
        env_api_key: str,
        name: str,
        event: str,
        aggregation: str = "sum",
        direction: str = "down",
        *,
        existing: list[dict] | None = None,
    ) -> dict:
        """GET/POST /api/v1/environments/{key}/experiment-metrics/
        definition must carry {"version": 1, "event": "<event name>"}.
        existing: the list from list_metrics, to skip one GET per metric."""
        if existing is None:
            existing = self.list_metrics(env_api_key)
        for m in existing:
            if m["name"] == name:
                return m
        return self._req(
            "POST",
            f"/api/v1/environments/{env_api_key}/experiment-metrics/",
            json={
                "name": name,
                "description": name,
                "aggregation": aggregation,
                "direction": direction,
                "definition": {"version": 1, "event": event},
            },
        )

    def create_experiment(
        self,
        env_api_key: str,
        feature_id: int,
        name: str,
        hypothesis: str,
        metric_id: int,
        control_value: str,
        mv: list[tuple[int, float]],
        expected_direction: str = "decrease",
    ) -> dict:
        """POST /api/v1/environments/{key}/experiments/ creates a draft experiment.
        It does not start it. start_experiment starts it."""
        for e in self._results(
            self._req("GET", f"/api/v1/environments/{env_api_key}/experiments/")
        ):
            if e["name"] == name:
                return e
        return self._req(
            "POST",
            f"/api/v1/environments/{env_api_key}/experiments/",
            json={
                "feature": feature_id,
                "name": name,
                "hypothesis": hypothesis,
                "metrics": [{"metric": metric_id, "expected_direction": expected_direction}],
                "experiment_rollout": {
                    "enabled": True,
                    "rollout_percentage": 100,
                    "feature_state_value": {"type": "string", "value": control_value},
                    "multivariate_feature_state_values": [
                        {"multivariate_feature_option": oid, "percentage_allocation": pct}
                        for oid, pct in mv
                    ],
                },
            },
        )

    def start_experiment(self, env_api_key: str, experiment_id: int) -> dict:
        """POST /api/v1/environments/{key}/experiments/{id}/start/"""
        return self._req(
            "POST",
            f"/api/v1/environments/{env_api_key}/experiments/{experiment_id}/start/",
            json={},
        )
