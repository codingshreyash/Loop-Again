"""The data validators pass on the files they are documented to validate.

Invocations come from the scripts' own docstrings and docs/procedural_scenarios.md.
"""
import subprocess
import sys

import pytest

from conftest import REPO

CASES = [
    ("validate_scenarios career_pilot+career_v2",
     ["scripts/data/validate_scenarios.py", "data/scenarios/career_pilot.jsonl", "data/scenarios/career_v2.jsonl"]),
    ("validate_procedural default (procedural_v0)", ["scripts/data/validate_procedural.py"]),
    ("validate_procedural hard_calib",
     ["scripts/data/validate_procedural.py", "data/scenarios/procedural/hard_calib.jsonl"]),
]


@pytest.mark.parametrize("name,args", CASES, ids=[c[0] for c in CASES])
def test_validator(name, args):
    for a in args:
        if a.endswith(".jsonl") and not (REPO / a).exists():
            pytest.skip(f"data file missing: {a}")
    r = subprocess.run([sys.executable] + args, cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"exit {r.returncode}\nstdout tail:\n{r.stdout[-3000:]}\nstderr tail:\n{r.stderr[-2000:]}"
