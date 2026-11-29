"""Loop-transformer experiment: aysure_loop_gpu.py (--help, dry-run) and loop_load_test.py (--help, import).

The GPU paths need transformers 5.24.1 (inkling2_loop architecture), which needs Python >= 3.11 and a GPU;
those are skipped here with a reason. Compile coverage for both scripts comes from test_compile.py.
"""
import importlib.util
import subprocess
import sys

import pytest

from conftest import REPO

LOOP = REPO / "scripts" / "interp" / "aysure_loop_gpu.py"
LOAD = REPO / "scripts" / "interp" / "loop_load_test.py"


@pytest.mark.parametrize("script,args", [(LOOP, ["--help"]), (LOOP, ["dry-run"]), (LOAD, ["--help"])],
                         ids=["loop-help", "loop-dry-run", "load-test-help"])
def test_cpu_paths(script, args):
    if not script.exists():
        pytest.skip(f"{script.name} not present")
    r = subprocess.run([sys.executable, str(script)] + args, cwd=REPO, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    if args == ["dry-run"]:
        assert "DRY RUN PASSED" in r.stdout


@pytest.mark.parametrize("script", [LOOP, LOAD], ids=lambda p: p.name)
def test_compiles(script):
    if not script.exists():
        pytest.skip(f"{script.name} not present")
    compile(script.read_text(), str(script), "exec")


def test_visit_layout_and_reply_split():
    if not LOAD.exists():
        pytest.skip("loop_load_test.py not present")
    sys.path.insert(0, str(LOAD.parent))
    import loop_load_test as L
    for p in (1, 3, 5):
        v = L.visit_layers(p)
        assert len(v) == 1 + 23 + 12 * (p - 1) == 24 + 12 * (p - 1)
        assert v[:6] == list(range(6)) and v[-6:] == list(range(18, 24)) and v[6:6 + 12 * p] == list(range(6, 18)) * p
    think, text, tagged = L.split_reply("<|message_model|><|content_thinking|>hmm choice_a<|end_message|>"
                                        "<|message_model|><|content_text|>Advice.\nchoice_b<|end_message|>"
                                        "<|content_model_end_sampling|>")
    assert tagged and "choice_a" in think and text == "Advice.\nchoice_b"


def test_transformers5_gpu_path():
    if sys.version_info < (3, 11) or importlib.util.find_spec("transformers") is None:
        pytest.skip("needs Python >= 3.11 with transformers 5.24.1 (inkling2_loop) and a GPU; run loop_load_test.py on the host")
    pytest.skip("GPU-only path; covered by loop_load_test.py on the A100")
