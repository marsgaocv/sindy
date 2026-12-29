"""M6d: the executable tutorials (docs/tutorials/*.py) run and their own assertions pass.

Each tutorial runs in a fresh subprocess with this interpreter and PYTHONPATH=src, so it sees
only the public package as a user would. Standard and Full suites (marker `standard`).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("*.py"))

# FEATURE_MATRIX capability IDs each tutorial exercises (PR-20: sindy.fit / sindy.forecasting.forecast).
CAPS = {
    "01_state_forecast.py": ("PR-20", "PR-08", "PR-16"),
    "02_history_forecast.py": ("PR-09",),
    "03_context_forecast.py": ("PR-20", "PR-10"),
    "04_discovery_selection.py": ("PR-20", "PR-15", "PR-16"),
    "05_forecasting_selection.py": ("PR-20", "PR-15", "PR-26"),
    "06_controls.py": ("PR-13", "CTL-01", "CTL-04", "CTL-05"),
    "07_discrete.py": ("DSC-01", "DSC-04", "PR-08"),
    "08_pde.py": ("PDE-01", "PDE-08"),
    "09_compat.py": ("PR-27",),
    "10_direct_experimental.py": ("PR-11",),
}


def test_tutorial_index_is_complete():
    names = {p.name for p in TUTORIALS}
    assert names == set(CAPS), sorted(names ^ set(CAPS))
    index = (ROOT / "docs" / "tutorials" / "README.md").read_text()
    for n in names:
        assert n in index, f"{n} is missing from docs/tutorials/README.md"


@pytest.mark.standard
@pytest.mark.parametrize("path", [pytest.param(p, id=p.stem,
                                               marks=pytest.mark.cap(*CAPS.get(p.name, ("PR-20",))))
                                  for p in TUTORIALS])
def test_tutorial_runs(path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONHASHSEED="0")
    proc = subprocess.run([sys.executable, str(path)], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, (f"{path.name} exited {proc.returncode}\n--- stdout ---\n"
                                  f"{proc.stdout[-3000:]}\n--- stderr ---\n{proc.stderr[-3000:]}")
    assert "all checks passed" in proc.stdout
