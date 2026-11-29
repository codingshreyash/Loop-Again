"""Each scripts/interp/aysure_*.py answers --help with exit 0.

Skipped per-script with a reason when --help fails only because a third-party dependency
(torch, transformers, ...) is not installed in this environment.
"""
import re
import subprocess
import sys

import pytest

from conftest import REPO

SCRIPTS = sorted((REPO / "scripts" / "interp").glob("aysure_*.py"))


def test_any_aysure_scripts():
    if not SCRIPTS:
        pytest.skip("no scripts/interp/aysure_*.py yet")


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_help_exits_zero(path):
    r = subprocess.run([sys.executable, str(path), "--help"], cwd=REPO, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        m = re.search(r"ModuleNotFoundError: No module named '([^'.]+)", r.stderr)
        if m and not (REPO / "scripts" / "interp" / f"{m.group(1)}.py").exists() \
                and not (REPO / "scripts" / "lib" / f"{m.group(1)}.py").exists():
            pytest.skip(f"third-party dependency not installed: {m.group(1)} (--help imports it before parsing args)")
    assert r.returncode == 0, f"exit {r.returncode}\nstderr:\n{r.stderr[-2000:]}"
    assert "usage" in r.stdout.lower(), "--help printed no usage text"


GPU = REPO / "scripts" / "interp" / "aysure_gate_gpu.py"
OFFLINE = REPO / "scripts" / "interp" / "aysure_offline_gate.py"


@pytest.mark.parametrize("model", ["gemma2-9b", "qwen3-4b"])
def test_gpu_dry_run(model):
    if not GPU.exists():
        pytest.skip("aysure_gate_gpu.py not present")
    r = subprocess.run([sys.executable, str(GPU), "dry-run", "--model", model], cwd=REPO,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "dry-run OK" in r.stdout, r.stderr[-2000:]


def test_offline_gate_reproduces(tmp_path):
    committed = REPO / "results" / "interp" / "aysure_offline_gate.json"
    if not (OFFLINE.exists() and committed.exists()):
        pytest.skip("offline gate script or its saved output not present")
    out = tmp_path / "repro.json"
    r = subprocess.run([sys.executable, str(OFFLINE), "--out", str(out)], cwd=REPO,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert out.read_bytes() == committed.read_bytes(), "rerun output differs from results/interp/aysure_offline_gate.json"
