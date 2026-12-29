"""M8b: every ```python block of README.md and docs/guide/*.md runs.

The blocks of one file run in order in one fresh subprocess and share their namespace, with
PYTHONPATH=src, in a temporary working directory, and with FutureWarning (API v1 names) as an
error. A fragment that is intentionally not runnable uses a ```python-norun fence.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs" / "guide").glob("*.md"))]
FENCE = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)

RUNNER = """
import warnings
warnings.simplefilter("error", FutureWarning)
ns = {"__name__": "__main__"}
for name, code in BLOCKS:
    exec(compile(code, name, "exec"), ns)
print("all blocks ran")
"""


def blocks(path):
    text = path.read_text()
    return [(f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, m.start()) + 2}", m.group(1))
            for m in FENCE.finditer(text)]


def test_every_doc_has_blocks():
    for p in DOCS:
        assert blocks(p), f"{p.name} has no ```python block"


@pytest.mark.standard
@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.stem)
def test_doc_blocks_run(path, tmp_path):
    script = f"BLOCKS = {blocks(path)!r}\n" + RUNNER
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONHASHSEED="0")
    proc = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, (f"{path.name} exited {proc.returncode}\n--- stdout ---\n"
                                  f"{proc.stdout[-3000:]}\n--- stderr ---\n{proc.stderr[-3000:]}")
    assert "all blocks ran" in proc.stdout
