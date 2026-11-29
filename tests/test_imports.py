"""scripts/lib/*.py and scripts/analysis/*.py import cleanly.

Each module is imported in a fresh subprocess (cwd = repo root, argv = [path]) so module-level
code cannot leak state between tests. A module is skipped, with the reason, when:
  - a third-party dependency (torch, transformers, numpy, sklearn, ...) is not installed, or
  - it has no __main__ guard and its module-level argparse exits because no arguments were given.
"""
import subprocess
import sys

import pytest

from conftest import REPO

FILES = sorted((REPO / "scripts" / "lib").glob("*.py")) + sorted((REPO / "scripts" / "analysis").glob("*.py"))

PROBE = r"""
import importlib.util, sys
path = sys.argv[1]
sys.argv = [path]
for d in ("scripts/lib", "scripts/analysis", "scripts/run", "scripts/data"):
    sys.path.insert(0, d)
spec = importlib.util.spec_from_file_location("mod_under_test", path)
mod = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(mod)
except ModuleNotFoundError as e:
    print("MISSING_DEP", e.name); sys.exit(3)
except SystemExit as e:
    print("SYSTEMEXIT", e.code); sys.exit(4)
"""


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_imports(path):
    r = subprocess.run([sys.executable, "-c", PROBE, str(path)], cwd=REPO,
                       capture_output=True, text=True, timeout=120)
    if r.returncode == 3:
        dep = r.stdout.split()[-1]
        # a missing *local* module is a real failure, not an environment gap
        if not any((REPO / "scripts" / d / f"{dep}.py").exists() for d in ("lib", "analysis", "run", "data")):
            pytest.skip(f"third-party dependency not installed: {dep}")
    if r.returncode == 4 and "__name__" not in path.read_text():
        pytest.skip("no __main__ guard; module-level argparse exits without CLI args")
    assert r.returncode == 0, f"exit {r.returncode}\nstdout:\n{r.stdout[-2000:]}\nstderr:\n{r.stderr[-2000:]}"
