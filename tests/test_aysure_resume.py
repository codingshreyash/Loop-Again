"""Resume behavior of aysure_gate_gpu.py's JSONL helpers (stdlib only; no torch needed to import the module).

Simulates a hard kill that leaves a partial last line, then a resumed run that appends more rows.
"""
import importlib.util
import json

import pytest

from conftest import REPO

PATH = REPO / "scripts" / "interp" / "aysure_gate_gpu.py"


@pytest.fixture(scope="module")
def gpu():
    if not PATH.exists():
        pytest.skip("aysure_gate_gpu.py not present")
    import sys
    sys.path.insert(0, str(PATH.parent))
    spec = importlib.util.spec_from_file_location("aysure_gate_gpu_under_test", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_truncated_last_line_is_skipped(gpu, tmp_path):
    f = tmp_path / "turn1.jsonl"
    f.write_text(json.dumps({"key": "a"}) + "\n" + '{"key": "b", "te')
    assert [r["key"] for r in gpu.read_jsonl(f)] == ["a"]


def test_append_after_truncated_line_then_read(gpu, tmp_path):
    """After a hard kill, the resumed run appends; the file must still read back (b re-done, c new)."""
    f = tmp_path / "turn1.jsonl"
    f.write_text(json.dumps({"key": "a"}) + "\n" + '{"key": "b", "te')
    done = {r["key"] for r in gpu.read_jsonl(f)}
    gpu.append_jsonl(f, [{"key": k} for k in ("b", "c") if k not in done])
    assert sorted(r["key"] for r in gpu.read_jsonl(f)) == ["a", "b", "c"]


@pytest.mark.parametrize("initial,expected", [
    ("", ["n"]),                                         # empty file
    ('{"key": "x", "te', ["n"]),                         # no newline at all: whole partial line cut
    ('{"key": "a"}\n', ["a", "n"]),                      # clean file: untouched
    ('{"key": "a"}\n{"key": "b"}\n{"key"', ["a", "b", "n"]),
])
def test_append_edge_cases(gpu, tmp_path, initial, expected):
    f = tmp_path / "x.jsonl"
    f.write_text(initial)
    gpu.append_jsonl(f, [{"key": "n"}])
    assert [r["key"] for r in gpu.read_jsonl(f)] == expected
    assert f.read_text().endswith("\n")


def test_append_creates_missing_file(gpu, tmp_path):
    f = tmp_path / "new.jsonl"
    gpu.append_jsonl(f, [{"key": "n"}])
    assert gpu.read_jsonl(f) == [{"key": "n"}]
