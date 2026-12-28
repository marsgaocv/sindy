"""M5 negative controls: the independent oracles pass on the package and detect every
injected M5 defect (sindy-bench/tools/negative_controls_m5.py)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.cap("PDE-01", "PDE-08", "DIF-08", "DIF-10", "OPT-17", "OPT-13", "OPT-10",
                 "ENS-01", "LIB-17")
@pytest.mark.slow
def test_m5_negative_controls_all_detected(tmp_path):
    # writes to tmp_path only: running the suite never rewrites the committed evidence;
    # the frozen M4 controls are covered by test_negative_controls_m4.py (--skip-m4 here)
    p = subprocess.run([sys.executable, str(ROOT / "sindy-bench/tools/negative_controls_m5.py"),
                        "--out", str(tmp_path), "--skip-m4"], capture_output=True, text=True,
                       timeout=1800)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    out = json.loads((tmp_path / "m5_negative_controls.json").read_text())
    assert out["specificity_ok"] and out["all_detected"]
    assert len(out["defects"]) >= 12
    assert out["defects"]["pde-dx-scale"]["detected"]       # the replay blind spot
