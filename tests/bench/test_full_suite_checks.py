"""Full-suite-only checks (docs/TESTING.md): a differential comparison against pinned PySINDy
through the benchmark adapters (`reference`, needs the sindy-ref environment) and an upstream
replay smoke with a negative control (`slow`, needs the sindy-replay environment). Each skips
when its environment is absent (for example on a CI runner)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
ENVS = Path(os.environ.get("SINDY_ENVS", Path.home() / "anaconda3" / "envs"))
REF_PY = ENVS / "sindy-ref" / "bin" / "python"
REPLAY_PY = ENVS / "sindy-replay" / "bin" / "python"


def _lorenz_case(tmp: Path) -> dict:
    t = np.arange(0, 8, 0.002)
    rhs = lambda _, s: [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]]
    x = solve_ivp(rhs, (t[0], t[-1]), [-8.0, 8.0, 27.0], t_eval=t, rtol=1e-12, atol=1e-12).y.T
    rng = np.random.default_rng(0)
    xq = x[::50] + 0.1 * rng.normal(size=x[::50].shape)
    np.savez(tmp / "fit.npz", t=t, x_train=x[None])
    np.savez(tmp / "query.npz", x_query=xq[None], t_forecast=t[:500], x0=x[:1])
    spec = {"system": "lorenz", "kind": "ode", "dim": 3, "state_names": ["x", "y", "z"],
            "task": "derivative", "dtype": "float64", "timing": {"warmups": 0, "repeats": 1},
            "method": {"differentiation": {"type": "finite_difference", "order": 2,
                                           "boundary": "drop"},
                       "optimizer": {"type": "stlsq", "threshold": 0.1, "alpha": 0.05,
                                     "max_iter": 20, "normalize_columns": False},
                       "library": {"type": "polynomial", "degree": 2}},
            "fit_path": str(tmp / "fit.npz"), "query_path": str(tmp / "query.npz"),
            "output_path": "", "data_hash": "test", "generator": "test"}
    return spec


def _run_adapter(py, adapter, spec, tmp: Path, tag: str):
    d = tmp / tag
    d.mkdir()
    s = dict(spec, output_path=str(d / "output.npz"))
    inp = {"run_id": "test", "task_key": tag, "spec": s, "case": {"system": spec["system"]},
           "output_dir": str(d),
           "artifact_dir": str(d), "attempt": 1}
    (d / "input.json").write_text(json.dumps(inp))
    p = subprocess.run([str(py), str(ROOT / "sindy-bench" / "adapters" / adapter), "--input",
                        str(d / "input.json"), "--output", str(d / "result.json")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    res = json.loads((d / "result.json").read_text())
    assert res["status"] == "completed", res["failure_reason"]
    return res, np.load(d / "output.npz")


@pytest.mark.reference
@pytest.mark.cap("PR-25", "OPT-01", "LIB-01", "DIF-03")
def test_reference_lorenz_stlsq_matches_pysindy_through_adapters(tmp_path):
    """The candidate and pinned PySINDy 2.1.0 (sindy-ref) fit the same Lorenz data with the same
    configuration through their adapters: same terms, same support, coefficients and derivative
    predictions agreeing to 1e-9 relative (M3 class-1 parity)."""
    if not REF_PY.exists():
        pytest.skip(f"sindy-ref environment not found at {REF_PY}")
    spec = _lorenz_case(tmp_path)
    rres, ref = _run_adapter(REF_PY, "pysindy_ref.py", spec, tmp_path, "ref")
    cres, cand = _run_adapter(sys.executable, "sindy_candidate_v2.py", spec, tmp_path, "cand")
    assert "pysindy" in rres["provenance"]["modules"]
    assert "pysindy" not in cres["provenance"]["modules"]
    assert json.loads(str(ref["terms_json"])) == json.loads(str(cand["terms_json"]))
    np.testing.assert_array_equal(ref["coef"] != 0, cand["coef"] != 0)
    assert np.count_nonzero(cand["coef"]) == 7                    # the Lorenz terms
    scale = np.abs(ref["coef"]).max()
    np.testing.assert_allclose(cand["coef"], ref["coef"], rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(cand["deriv_pred"], ref["deriv_pred"], rtol=0,
                               atol=1e-9 * np.abs(ref["deriv_pred"]).max())


@pytest.mark.slow
@pytest.mark.cap("PR-27", "OPT-27", "OPT-29")
def test_replay_smoke_with_negative_control(tmp_path):
    """Upstream replay of test_optimizers.py on the candidate plus one broken copy
    (stlsq-threshold-x2): the wrapped-optimizer tests fixed in M6d pass on the candidate, and
    the broken copy loses passes (the replay detects it)."""
    if not REPLAY_PY.exists():
        pytest.skip(f"sindy-replay environment not found at {REPLAY_PY}")
    out = tmp_path / "replay"
    p = subprocess.run([sys.executable, str(ROOT / "sindy-bench" / "replay" / "run_replay.py"),
                        "--out", str(out), "--files", "test/test_optimizers/test_optimizers.py",
                        "--break", "stlsq-threshold-x2", "--no-diagnostic", "--jobs", "4"],
                       capture_output=True, text=True, timeout=1800, cwd=ROOT)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    rows = {r["nodeid"]: r for r in map(json.loads, (out / "outcomes.jsonl").open())}
    for t in ("test_fit[STLSQ]", "test_fit[SR3]", "test_fit[ConstrainedSR3]",
              "test_fit[DummyLinearModel]", "test_bad_optimizers"):
        assert rows[f"test/test_optimizers/test_optimizers.py::{t}"]["replay_outcome"] == \
            "unchanged pass", t
    summary = json.loads((out / "summary.json").read_text())
    neg = summary["negative_controls"]["stlsq-threshold-x2"]["counts"]["unchanged pass"]
    assert neg < summary["primary"]["counts"]["unchanged pass"]
