"""Flip a flag in the Development environment from the terminal.

    python starter/flip.py llm_model smart
    python starter/flip.py gateway_ready off            # on/off flag: toggles enabled
    python starter/flip.py tool_get_time off             # value flag: sets the value (and enables)
    python starter/flip.py system_prompt concise=50      # multivariate split, in percent
    python starter/flip.py llm_model fast --segment beta # change a segment override

The e2e tests import the functions below. Reads the admin token from .flagsmith/keys.env.
Exit codes: 0 done, 1 unexpected, 2 missing service or key (with a fix: line).
"""

from __future__ import annotations

import os
import pathlib
import sys
from dataclasses import dataclass

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from flagsmith_api import Api, FlagsmithApiError  # noqa: E402

ROOT = pathlib.Path(
    os.environ.get("STARTER_ROOT") or pathlib.Path(__file__).resolve().parent.parent
)


def _read_env_file(path: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    return out


@dataclass
class Client:
    api: Api
    env_key: str
    env_id: int
    project_id: int

    def feature(self, flag: str) -> dict:
        feats = self.api.list_features(self.project_id)
        if flag not in feats:
            raise KeyError(f"no flag named {flag}")
        return feats[flag]


def connect(base_url: str | None = None, keys_path: pathlib.Path | None = None) -> Client:
    """Build a client from .flagsmith/keys.env. Raises FileNotFoundError if the seed never ran."""
    keys = _read_env_file(keys_path or ROOT / ".flagsmith" / "keys.env")
    api = Api(base_url or os.environ.get("FLAGSMITH_URL", "http://localhost:8000"))
    api.token = keys["FLAGSMITH_ADMIN_TOKEN"]
    ek = keys["FLAGSMITH_ENV_KEY"]
    env = api._req("GET", f"/api/v1/environments/{ek}/")  # detail by key: id and project
    return Client(api, ek, env["id"], env["project"])


def set_enabled(flag: str, enabled: bool, client: Client | None = None) -> None:
    """Turn the flag on or off in Development. Leaves its value alone."""
    c = client or connect()
    c.api.set_env_state(c.env_key, c.feature(flag)["id"], enabled=enabled)


def set_value(flag: str, value: str, client: Client | None = None) -> None:
    """Set the flag's value and enable it."""
    c = client or connect()
    c.api.set_env_state(c.env_key, c.feature(flag)["id"], enabled=True, value=value)


def set_segment_override(
    flag: str, segment: str, value: str, client: Client | None = None, enabled: bool = True
) -> None:
    """Set the value a segment gets. Replaces an override, keeps the prerequisite on top."""
    c = client or connect()
    feat = c.feature(flag)
    seg = next(
        s
        for s in c.api._results(c.api._req("GET", f"/api/v1/projects/{c.project_id}/segments/"))
        if s["name"] == segment
    )
    for row in c.api.list_feature_segments(c.env_id, feat["id"]):
        if row["segment"] == seg["id"]:
            c.api.delete_feature_segment(row["id"])
    c.api.set_segment_override(
        c.env_key, feat["id"], seg["id"], value=value, enabled=enabled, priority=1
    )


def set_split(flag: str, split: dict[str, float], client: Client | None = None) -> None:
    """Set a multivariate split in percent, e.g. {"concise": 50}. The rest stays control."""
    c = client or connect()
    feat = c.feature(flag)
    ids = {o["key"]: o["id"] for o in feat["multivariate_options"]}
    missing = [k for k in split if k not in ids]
    if missing:
        raise KeyError(f"{flag} has no variant {missing}; variants: {sorted(ids)}")
    # PATCH ignores the percentages of an existing row, so send the whole state with PUT.
    st = c.api.get_env_state(c.env_key, feat["id"])
    rows = {
        r["multivariate_feature_option"]: r["id"] for r in st["multivariate_feature_state_values"]
    }
    mv = []
    for key, oid in ids.items():
        row = {
            "multivariate_feature_option": oid,
            "percentage_allocation": float(split.get(key, 0)),
        }
        if oid in rows:
            row["id"] = rows[oid]
        mv.append(row)
    body = {
        "id": st["id"],
        "enabled": True,
        "feature": feat["id"],
        "environment": c.env_id,
        "feature_state_value": st["feature_state_value"],
        "multivariate_feature_state_values": mv,
    }
    c.api._req("PUT", f"/api/v1/environments/{c.env_key}/featurestates/{st['id']}/", json=body)


def set_experiment_split(
    name: str,
    split: dict[str, float],
    client: Client | None = None,
    flag: str = "system_prompt",
    value: str | None = None,
) -> bool:
    """Set the variant percentages on an experiment's rollout.
    A draft experiment already keeps a rollout segment override on the flag. Flagsmith
    refuses direct edits to it, so this uses PATCH .../experiments/{id}/rollout/.
    `value` also replaces the control value the rollout serves (default: keep it).
    Returns False when the experiment does not exist."""
    c = client or connect()
    exps = c.api._results(c.api._req("GET", f"/api/v1/environments/{c.env_key}/experiments/"))
    exp = next((e for e in exps if e["name"] == name), None)
    if exp is None:
        return False
    feat = c.feature(flag)
    ids = {o["key"]: o["id"] for o in feat["multivariate_options"]}
    missing = [k for k in split if k not in ids]
    if missing:
        raise KeyError(f"{flag} has no variant {missing}; variants: {sorted(ids)}")
    if value is None:
        value = _rollout_value(c, feat["id"], exp["id"])
    body = {
        "enabled": True,
        "rollout_percentage": 100,
        "feature_state_value": {"type": "string", "value": value},
        "multivariate_feature_state_values": [
            {"multivariate_feature_option": oid, "percentage_allocation": float(split.get(k, 0))}
            for k, oid in ids.items()
        ],
    }
    c.api._req(
        "PATCH", f"/api/v1/environments/{c.env_key}/experiments/{exp['id']}/rollout/", json=body
    )
    return True


def _rollout_value(c: Client, feature_id: int, exp_id: int) -> str:
    """The control value the experiment's rollout segment override serves now."""
    row = next(
        r
        for r in c.api.list_feature_segments(c.env_id, feature_id)
        if r.get("segment_name") == f"experiment-{exp_id}-rollout"
    )
    data = c.api._req(
        "GET",
        "/api/v1/features/featurestates/",
        params={"environment": c.env_id, "feature": feature_id, "segment": row["segment"]},
    )
    st = next(x for x in c.api._results(data) if x.get("feature_segment") == row["id"])
    return st["feature_state_value"]["string_value"]


def flip(flag: str, value: str, *, segment: str | None = None, client: Client | None = None) -> str:
    """Flip `flag` to `value`. Returns one line saying what changed.

    on/off flag (no value): `on`/`off` toggles enabled.  Value flag: sets the value, enables.
    `name=pct` on a multivariate flag sets that variant's percentage.
    `segment=` edits that segment's override."""
    c = client or connect()
    feat = c.feature(flag)
    if segment:
        set_segment_override(flag, segment, value, c)
        return f"{flag} = {value} for segment {segment}"
    if "=" in value and feat.get("multivariate_options"):
        name, _, pct = value.partition("=")
        set_split(flag, {name: float(pct)}, c)
        return f"{flag}: {name} at {pct}%"
    if feat.get("initial_value") in (None, "") and value in ("on", "off"):
        set_enabled(flag, value == "on", c)
        return f"{flag} {value}"
    set_value(flag, value, c)
    return f"{flag} = {value}"


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]
    segment = argv[argv.index("--segment") + 1] if "--segment" in argv else None
    if segment:
        args.remove(segment)
    if len(args) != 2:
        print("usage: python starter/flip.py <flag> <value> [--segment NAME]", file=sys.stderr)
        return 2
    try:
        print(flip(args[0], args[1], segment=segment))
        return 0
    except FileNotFoundError:
        print(
            "no .flagsmith/keys.env\nfix: run ./start.sh (or python starter/seed.py) first",
            file=sys.stderr,
        )
        return 2
    except KeyError as exc:
        print(f"{exc.args[0]}\nfix: names are listed in flagsmith_flags.txt", file=sys.stderr)
        return 2
    except FlagsmithApiError as exc:
        print(f"Flagsmith refused the change: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:  # connection errors
        print(
            f"cannot reach Flagsmith ({exc})\nfix: check curl -sf http://localhost:8000/health",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
