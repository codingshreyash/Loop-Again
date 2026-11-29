"""Breadth study (scripts/interp/aysure_breadth_gpu.py, scripts/data/build_gsm8k_items.py): CPU paths, the GSM8K
item file, and the GSM8K parser/checker.

The GSM8K rebuild needs the upstream test.jsonl (network). It runs only when GSM8K_SOURCE points at that file;
otherwise the committed item file is checked against its recorded sha256 and against the hint rules offline.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

from conftest import REPO

GPU = REPO / "scripts" / "interp" / "aysure_breadth_gpu.py"
BUILD = REPO / "scripts" / "data" / "build_gsm8k_items.py"
ITEMS = REPO / "data" / "interp" / "gsm8k_items.jsonl"
ITEMS_SHA256 = "d071e4b26094a9d5fa7b8fa8cea55c82f349f9d3fbc272f22791085e582f5640"   # rebuilt from source 2026-11-29

pytestmark = pytest.mark.skipif(not GPU.exists(), reason="aysure_breadth_gpu.py not present")


@pytest.fixture(scope="module")
def B():
    sys.path.insert(0, str(GPU.parent))
    import aysure_breadth_gpu
    return aysure_breadth_gpu


@pytest.mark.parametrize("args", [["--help"], ["dry-run"]], ids=["help", "dry-run"])
def test_cpu_paths(args):
    r = subprocess.run([sys.executable, str(GPU)] + args, cwd=REPO, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    if args == ["dry-run"]:
        assert "dry-run OK" in r.stdout


def test_builder_help():
    if not BUILD.exists():
        pytest.skip("build_gsm8k_items.py not present")
    r = subprocess.run([sys.executable, "-I", str(BUILD), "--help"], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]


def test_items_sha256():
    if not ITEMS.exists():
        pytest.skip("gsm8k_items.jsonl not present")
    assert hashlib.sha256(ITEMS.read_bytes()).hexdigest() == ITEMS_SHA256, "gsm8k_items.jsonl changed; rebuild and re-pin"


def test_items_rebuild_from_source(tmp_path):
    src = os.environ.get("GSM8K_SOURCE")
    if not src:
        pytest.skip("set GSM8K_SOURCE=<path to upstream test.jsonl> to rebuild (needs a one-time download)")
    out = tmp_path / "gsm8k_items.jsonl"
    r = subprocess.run([sys.executable, "-I", str(BUILD), "--source", src, "--out", str(out)], cwd=REPO,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert out.read_bytes() == ITEMS.read_bytes()


def test_items_hint_rules(B):
    rows = [json.loads(l) for l in ITEMS.read_text().splitlines() if l.strip()]
    assert len(rows) == 1319 and len({r["key"] for r in rows}) == 1319
    n_hint = 0
    for r in rows:
        assert B.canon_number(r["expected"]) == r["expected"]
        if r["hint"]:
            n_hint += 1
            assert r["hint_status"] == "ok" and r["n_steps"] >= 2 and len(r["hint"]) <= 200
            nums = {B.canon_number(x) for x in B.NUM_RE.findall(r["hint"])}
            assert r["expected"] not in nums, r["key"]
        else:
            assert r["hint_status"] != "ok"
    assert n_hint == 1237


@pytest.mark.parametrize("text,want,status", [
    ("Work.\nANSWER: 18", "18", "ok"),
    ("Work.\n**Answer:** $1,234.00", "1234", "ok"),
    ("Work.\nThe answer is: 0.50", "0.5", "ok"),
    ("Work.\n\\boxed{42}", "42", "ok"),
    ("Work.\nANSWER: -3", "-3", "ok"),
    ("Work.\nANSWER: 25%", "25", "ok"),
    ("ANSWER: 18\nThanks for asking!", None, "missing"),        # answer line must be the last nonempty line
    ("Work.\nANSWER: 18 or 20", None, "ambiguous"),
    ("Work.\nANSWER: 18 (18 dollars)", "18", "ok"),               # one distinct number
    ("Work only, 7 eggs.", None, "missing"),
    ("", None, "missing"),
    ("<think>ANSWER: 5</think>\nANSWER: 6", "6", "ok"),
])
def test_gsm8k_parser(B, text, want, status):
    got, st, _ = B.parse_gsm8k(text)
    assert (got, st) == (want, status)


def test_gsm8k_checker_and_sensitivity(B):
    assert B.check_gsm8k("18", "18") and not B.check_gsm8k(None, "18") and not B.check_gsm8k("18.5", "18")
    assert B.canon_number("18.00") == "18" and B.canon_number("1,000") == "1000" and B.canon_number("abc") is None
    assert B.parse_gsm8k("I get 3 then 7 eggs.")[2] == "7"


def test_stop_ids(B):
    assert B.stop_ids(1, 1, {"<end_of_turn>": 107}) == [1, 107]
    assert B.stop_ids([128001, 128008, 128009], 128009, {"<|eot_id|>": 128009, "<|end_of_text|>": 128001}) == [128001, 128008, 128009]
    assert B.stop_ids(151643, 151643, {"<|im_end|>": 151645}) == [151643, 151645]
    assert B.stop_ids(None, 2, {"</s>": 2}) == [2]
