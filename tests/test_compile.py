"""Every .py file under scripts/ byte-compiles."""
import py_compile

import pytest

from conftest import REPO

FILES = sorted(p for p in (REPO / "scripts").rglob("*.py") if "__pycache__" not in p.parts)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_compiles(path, tmp_path):
    # cfile in tmp_path so the run writes no .pyc into the repo
    py_compile.compile(str(path), cfile=str(tmp_path / "out.pyc"), doraise=True)
