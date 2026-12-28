"""INT-03 (compat-shim): scikit-learn GridSearchCV / TimeSeriesSplit over the compat `SINDy`
with the time array passed in the `y` position (upstream test_pysindy.py:492 route; M7-R10).

scikit-learn is not a dependency of the package env (sindy-dev). The search runs in the current
interpreter when scikit-learn is importable, otherwise in the sindy-replay environment (sindy-dev
plus the upstream test dependencies, sindy-bench/replay/README.md) against this tree's src/.
It skips only when neither is available (for example on a CI runner without the replay env)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENVS = Path(os.environ.get("SINDY_ENVS", Path.home() / "anaconda3" / "envs"))
REPLAY_PY = ENVS / "sindy-replay" / "bin" / "python"

SCRIPT = r'''
import json, warnings
import numpy as np
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sindy.compat import pysindy as ps

t = np.arange(0, 10, 0.002)
x = np.c_[np.cos(t) * np.exp(-0.1 * t), -np.sin(t) * np.exp(-0.1 * t)]
x = x + 1e-4 * np.random.default_rng(0).normal(size=x.shape)
model = ps.SINDy(optimizer=ps.STLSQ(), feature_library=ps.PolynomialLibrary(degree=2))
grid = {"optimizer__threshold": [0.01, 0.05, 2.0], "feature_library__degree": [1, 2]}
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    s = GridSearchCV(model, grid, cv=TimeSeriesSplit(n_splits=3)).fit(x, y=t)
    s2 = GridSearchCV(model, grid, cv=TimeSeriesSplit(n_splits=3)).fit(x, t=0.002)
direct = ps.SINDy(optimizer=ps.STLSQ(threshold=s.best_params_["optimizer__threshold"]),
                  feature_library=ps.PolynomialLibrary(
                      degree=s.best_params_["feature_library__degree"])).fit(x, t=t)
print(json.dumps({
    "best_params": s.best_params_, "scores": [float(v) for v in s.cv_results_["mean_test_score"]],
    "params": [{k: v for k, v in p.items()} for p in s.cv_results_["params"]],
    "coef": s.best_estimator_.coefficients().tolist(),
    "direct_coef": direct.coefficients().tolist(),
    "scalar_t_scores": [float(v) for v in s2.cv_results_["mean_test_score"]]}))
'''


def _run():
    try:
        import sklearn  # noqa: F401
        py = sys.executable
    except ImportError:
        if not REPLAY_PY.exists():
            pytest.skip(f"scikit-learn absent and no sindy-replay environment at {REPLAY_PY}")
        py = str(REPLAY_PY)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([py, "-c", SCRIPT], capture_output=True, text=True, timeout=600, env=env,
                       cwd=ROOT)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


@pytest.mark.cap("INT-03")
def test_gridsearchcv_timeseriessplit_with_t_in_y_position():
    import numpy as np
    r = _run()
    scores = np.array(r["scores"])
    assert np.all(np.isfinite(scores)), scores                # one finite score per candidate
    # the damped oscillator is linear: degree 1 with a small threshold is (one of) the best
    assert r["best_params"]["feature_library__degree"] == 1
    assert r["best_params"]["optimizer__threshold"] in (0.01, 0.05)
    best = scores.max()
    over = [s for s, p in zip(scores, r["params"]) if p["optimizer__threshold"] == 2.0]
    assert max(over) < best - 1.0                             # threshold 2 kills the model
    coef = np.array(r["coef"])
    np.testing.assert_allclose(coef, [[0.0, -0.1, 1.0], [0.0, -1.0, -0.1]], atol=1e-2)  # 1, x0, x1
    # best_estimator_ is refitted on the whole series = a direct fit with the chosen params
    np.testing.assert_allclose(coef, np.array(r["direct_coef"]), rtol=0, atol=1e-12)


@pytest.mark.cap("INT-03")
def test_gridsearchcv_scalar_t_gives_nan_scores_as_upstream():
    """Documented limitation (capability row issues, CA-5.6 CONF): with fit(x, t=dt) sklearn
    calls score(x_test) without t, so every score is NaN and best_params_ is arbitrary. The
    compat layer reproduces upstream here; only the array-t route above is the capability."""
    import numpy as np
    r = _run()
    assert np.all(np.isnan(r["scalar_t_scores"]))
