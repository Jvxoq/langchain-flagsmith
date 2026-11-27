"""Experiments row (T5.5): simulate.py --fake --users 60 exits 0 and prints the table.

The file name sorts last on purpose. simulate.py starts the concise-prompt experiment, and a
running experiment makes the Prompt versions row skip, so this runs after every other row.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from helpers import restore_seeded

ROOT = Path(__file__).resolve().parents[2]


def test_experiments_simulate_fake(client):
    try:
        run = subprocess.run(
            [sys.executable, "examples/simulate.py", "--fake", "--users", "60"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
    finally:
        restore_seeded(client)
    out = run.stdout + run.stderr
    assert run.returncode == 0, out[-2000:]
    assert "variant" in run.stdout, out[-2000:]
    rows = {line.split()[0]: line.split() for line in run.stdout.splitlines() if line.strip()}
    for variant in ("concise", "control"):
        assert variant in rows, f"no traffic for {variant}:\n{run.stdout[-1000:]}"
        assert int(rows[variant][1]) > 0
    assert "LFS0" not in out, out[-2000:]
