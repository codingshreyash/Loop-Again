"""aysure_contrast.py reproduces its saved output; aysure_contrast_gpu.py --help and dry-run work on CPU.

aysure_contrast.py writes to fixed paths under the repo root (derived from its own file location), so the
reproduction runs in a temporary mirror: the scripts are copied, the inputs are symlinked, and the repo's saved
results are never touched.
"""
import shutil
import subprocess
import sys

import pytest

from conftest import REPO

CONTRAST = REPO / "scripts" / "interp" / "aysure_contrast.py"
CGPU = REPO / "scripts" / "interp" / "aysure_contrast_gpu.py"
SAVED = REPO / "results" / "interp" / "aysure_contrast.json"


def test_contrast_reproduces(tmp_path):
    gate = REPO / "results" / "interp" / "aysure_gate"
    if not (CONTRAST.exists() and SAVED.exists() and gate.exists()):
        pytest.skip("aysure_contrast.py, its saved output, or the gate-run results are not present")
    if not list(gate.glob("*/resid_reask.pt")):
        pytest.skip("local-only .pt files (gitignored) are not present; the saved json includes .pt-derived numbers")
    shutil.copytree(REPO / "scripts" / "interp", tmp_path / "scripts" / "interp",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "data" / "interp").mkdir(parents=True)
    (tmp_path / "data" / "interp" / "gating_items.jsonl").symlink_to(REPO / "data" / "interp" / "gating_items.jsonl")
    (tmp_path / "results" / "interp").mkdir(parents=True)
    (tmp_path / "results" / "interp" / "aysure_gate").symlink_to(gate)
    r = subprocess.run([sys.executable, str(tmp_path / "scripts" / "interp" / "aysure_contrast.py")], cwd=tmp_path,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    out = tmp_path / "results" / "interp"
    assert (out / "aysure_contrast.json").read_bytes() == SAVED.read_bytes(), "contrast json differs"
    saved_txt = REPO / "results" / "interp" / "aysure_contrast.txt"
    if saved_txt.exists():
        assert (out / "aysure_contrast.txt").read_bytes() == saved_txt.read_bytes(), "contrast txt differs"


@pytest.mark.parametrize("args", [["--help"], ["dry-run"]], ids=["help", "dry-run"])
def test_contrast_gpu_cpu_paths(args):
    if not CGPU.exists():
        pytest.skip("aysure_contrast_gpu.py not present")
    r = subprocess.run([sys.executable, str(CGPU)] + args, cwd=REPO, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    if args == ["dry-run"]:
        assert "dry-run OK" in r.stdout
