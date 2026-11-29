"""The saved GPU-run analyses reproduce from the saved JSONL rows (stdlib only, no torch).

- aysure_posthoc.py -> results/interp/aysure_posthoc.{json,txt}
- aysure_gate_gpu.py analyze --model M -> results/interp/aysure_gate/M/analysis.json
  `analyze` reads only JSONL rows (the probe scores were already written to fit.jsonl on the GPU), so it needs
  no .pt file. It overwrites analysis.json in its outdir, so it runs on a copy of the JSONL files in tmp_path.
"""
import shutil
import subprocess
import sys

import pytest

from conftest import REPO

ROOT = REPO / "results" / "interp" / "aysure_gate"
POSTHOC = REPO / "scripts" / "interp" / "aysure_posthoc.py"
GPU = REPO / "scripts" / "interp" / "aysure_gate_gpu.py"


def test_posthoc_reproduces(tmp_path):
    saved = REPO / "results" / "interp" / "aysure_posthoc.json"
    if not (POSTHOC.exists() and saved.exists()):
        pytest.skip("aysure_posthoc.py or its saved output not present")
    out = tmp_path / "posthoc"
    r = subprocess.run([sys.executable, str(POSTHOC), "--out", str(out)], cwd=REPO,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "posthoc.json").read_bytes() == saved.read_bytes(), "posthoc json differs"
    saved_txt = REPO / "results" / "interp" / "aysure_posthoc.txt"
    if saved_txt.exists():
        assert (tmp_path / "posthoc.txt").read_bytes() == saved_txt.read_bytes(), "posthoc txt differs"


@pytest.mark.parametrize("model", ["gemma2-9b", "qwen3-4b"])
def test_analyze_reproduces(model, tmp_path):
    src = ROOT / model
    if not (src / "analysis.json").exists():
        pytest.skip(f"no saved analysis.json for {model}")
    dst = tmp_path / model
    dst.mkdir()
    for f in src.iterdir():
        if f.suffix == ".jsonl":
            shutil.copy(f, dst / f.name)
    r = subprocess.run([sys.executable, str(GPU), "analyze", "--model", model, "--outdir", str(tmp_path)],
                       cwd=REPO, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (dst / "analysis.json").read_bytes() == (src / "analysis.json").read_bytes(), "analysis.json differs"
