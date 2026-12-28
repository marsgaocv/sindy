"""M6 negative controls: the independent oracles pass on the package and detect every
injected M6 defect (sindy-bench/tools/negative_controls_m6.py)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.cap("PR-09", "PR-10", "PR-11", "PR-15", "PR-06", "PR-20")
@pytest.mark.slow
def test_m6_negative_controls_all_detected(tmp_path):
    # writes to tmp_path only: running the suite never rewrites the committed evidence
    p = subprocess.run([sys.executable, str(ROOT / "sindy-bench/tools/negative_controls_m6.py"),
                        "--out", str(tmp_path)], capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    out = json.loads((tmp_path / "m6_negative_controls.json").read_text())
    assert out["specificity_ok"] and out["all_detected"]
    assert len(out["defects"]) >= 12
    assert sum(d["class"] == "leakage" for d in out["defects"].values()) >= 2
    for name, d in out["defects"].items():
        if d["class"] == "leakage":                   # the gate: caught by a leakage oracle
            assert any(o.startswith("sel_") for o in d["failed_oracles"]), name
