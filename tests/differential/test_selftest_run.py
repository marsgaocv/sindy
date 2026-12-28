"""§4.1 D comparator proof on a real reference run: replay against an identical copy (all agree)
and against a deliberately perturbed copy (exactly the injected cases flagged, with the right class)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUN = "R20261226-163659"
EXPECT = {"coef_scale": "coef_mismatch", "support_drop": "support_mismatch",
          "forecast_nan": "output_mismatch", "input_perturb": "input_mismatch",
          "drop_forecast": "missing_output"}


@pytest.mark.skipif(not list((ROOT / "results" / "runs").glob(RUN + "*")),
                    reason="reference baseline run not present")
@pytest.mark.standard
def test_comparator_detects_injections(tmp_path):
    sys.path.insert(0, str(ROOT / "sindy-bench" / "tools"))
    import comparator_selftest
    inj = comparator_selftest.main(RUN, tmp_path)
    meta = json.loads((tmp_path / "injections.json").read_text())
    env = {**os.environ, "SINDY_RUNS_DIR": str(tmp_path / "runs")}

    def diff(a, b):
        p = subprocess.run([str(ROOT / "h"), "diff", "--base", a, "--candidate", b,
                            "--out", str(tmp_path / "differential")], env=env,
                           capture_output=True, text=True, cwd=ROOT)
        rows = {}
        for line in p.stdout.splitlines():
            parts = [c.strip() for c in line.strip("|").split("|")]
            if len(parts) >= 2 and "/" in parts[0]:
                rows[parts[0]] = parts[1]
        return p.returncode, rows

    rc, same = diff(meta["copy"], meta["copy"])
    assert rc == 0 and same and set(same.values()) == {"agree"}
    rc, pert = diff(meta["copy"], meta["perturbed"])
    assert rc == 1
    flagged = {c: k for c, k in pert.items() if k != "agree"}
    assert flagged == {c: EXPECT[v["kind"]] for c, v in inj.items()}
