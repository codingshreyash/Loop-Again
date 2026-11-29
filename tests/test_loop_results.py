"""Loop run results: aysure_loop_posthoc.py reproduces posthoc.{json,txt}, and `aysure_loop_gpu.py analyze`
reproduces analysis.{json,txt} for varloop and mini. Both write into their input folder, so they run on a copy."""
import shutil
import subprocess
import sys

import pytest

from conftest import REPO

ROOT = REPO / "results" / "interp" / "aysure_loop"
POST = REPO / "scripts" / "interp" / "aysure_loop_posthoc.py"
GPU = REPO / "scripts" / "interp" / "aysure_loop_gpu.py"


def copy_root(tmp_path):
    dst = tmp_path / "aysure_loop"
    shutil.copytree(ROOT, dst)
    return dst


def test_posthoc_reproduces(tmp_path):
    if not (POST.exists() and (ROOT / "posthoc.json").exists()):
        pytest.skip("aysure_loop_posthoc.py or its saved output not present")
    dst = copy_root(tmp_path)
    r = subprocess.run([sys.executable, str(POST), "--root", str(dst)], cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    for f in ("posthoc.json", "posthoc.txt"):
        assert (dst / f).read_bytes() == (ROOT / f).read_bytes(), f"{f} differs"


@pytest.mark.parametrize("model", ["varloop", "mini"])
def test_analyze_reproduces(model, tmp_path):
    if not (GPU.exists() and (ROOT / model / "analysis.json").exists()):
        pytest.skip(f"no saved analysis for {model}")
    dst = copy_root(tmp_path)
    r = subprocess.run([sys.executable, str(GPU), "analyze", "--model", model, "--outdir", str(dst)], cwd=REPO,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    for f in ("analysis.json", "analysis.txt"):
        assert (dst / model / f).read_bytes() == (ROOT / model / f).read_bytes(), f"{model}/{f} differs"
