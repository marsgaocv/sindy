"""S5: the independent oracles pass on the package and detect every injected defect."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.cap("PR-18", "DAT-M1")
@pytest.mark.slow
def test_m4_negative_controls_all_detected(tmp_path):
    # writes to tmp_path: running the suite must never rewrite committed evidence (review m-5)
    p = subprocess.run([sys.executable, str(ROOT / "sindy-bench/tools/negative_controls_m4.py"),
                        "--out", str(tmp_path)], capture_output=True, text=True, timeout=1200)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    out = json.loads((tmp_path / "m4_negative_controls.json").read_text())
    assert out["specificity_ok"] and out["all_detected"]
