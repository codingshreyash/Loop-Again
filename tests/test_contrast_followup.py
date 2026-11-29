"""Contrast GPU follow-up: aysure_contrast_followup.py reproduces its saved json/txt, and
`aysure_contrast_gpu.py summarize` reproduces summary.json and logs/contrast_summarize.log from the raw JSONL.

Both scripts write to fixed paths, so each runs in a temporary mirror: scripts copied, inputs symlinked or copied.
"""
import shutil
import subprocess
import sys

import pytest

from conftest import REPO

RES = REPO / "results" / "interp"
GPUOUT = RES / "aysure_contrast_gpu"
FOLLOW = REPO / "scripts" / "interp" / "aysure_contrast_followup.py"
CGPU = REPO / "scripts" / "interp" / "aysure_contrast_gpu.py"


def mirror(tmp_path):
    shutil.copytree(REPO / "scripts" / "interp", tmp_path / "scripts" / "interp", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "data" / "interp").mkdir(parents=True)
    (tmp_path / "data" / "interp" / "gating_items.jsonl").symlink_to(REPO / "data" / "interp" / "gating_items.jsonl")
    (tmp_path / "results" / "interp").mkdir(parents=True)
    return tmp_path


def test_followup_reproduces(tmp_path):
    saved = RES / "aysure_contrast_followup.json"
    if not (FOLLOW.exists() and saved.exists() and GPUOUT.exists()):
        pytest.skip("follow-up script, its saved output or the GPU outputs are not present")
    t = mirror(tmp_path)
    (t / "results" / "interp" / "aysure_contrast_gpu").symlink_to(GPUOUT)
    r = subprocess.run([sys.executable, str(t / "scripts" / "interp" / FOLLOW.name)], cwd=t,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (t / "results/interp/aysure_contrast_followup.json").read_bytes() == saved.read_bytes()
    assert (t / "results/interp/aysure_contrast_followup.txt").read_bytes() == (RES / "aysure_contrast_followup.txt").read_bytes()


def test_summarize_reproduces(tmp_path):
    log = GPUOUT / "logs" / "contrast_summarize.log"
    if not (CGPU.exists() and log.exists()):
        pytest.skip("contrast GPU outputs or the summarize log are not present")
    t = mirror(tmp_path)
    out = t / "results" / "interp" / "aysure_contrast_gpu"
    out.mkdir()
    for m in GPUOUT.iterdir():                      # model folders only (summarize treats every folder as a model)
        if m.is_dir() and m.name != "logs":
            shutil.copytree(m, out / m.name)
    r = subprocess.run([sys.executable, str(t / "scripts" / "interp" / CGPU.name), "summarize", "--outroot", str(out)],
                       cwd=t, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout == log.read_text(), "summarize output differs from logs/contrast_summarize.log"
    assert (out / "summary.json").read_bytes() == (GPUOUT / "summary.json").read_bytes()


def test_summarize_ignores_logs_folder(tmp_path):
    """Run summarize on the outroot as committed (with logs/); the logs folder must not appear as a model."""
    if not (CGPU.exists() and GPUOUT.exists()):
        pytest.skip("contrast GPU outputs are not present")
    t = mirror(tmp_path)
    out = t / "results" / "interp" / "aysure_contrast_gpu"
    shutil.copytree(GPUOUT, out)
    r = subprocess.run([sys.executable, str(t / "scripts" / "interp" / CGPU.name), "summarize", "--outroot", str(out)],
                       cwd=t, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "=== logs" not in r.stdout, "summarize treats results/.../logs as a model folder"
