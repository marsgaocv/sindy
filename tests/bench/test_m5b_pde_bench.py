"""M5b bench: PDE generators verified by refinement; PDE scorer on known coefficients."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
from sindy_bench import evaluate, systems  # noqa: E402

cap = pytest.mark.cap


@cap("PDE-06")
def test_lambda_omega_etdrk4_is_fourth_order_and_spectral():
    a, b = systems._lambda_omega_ic(np.random.default_rng(0), 32, 20.0, 1)
    t = np.array([0.0, 0.4])
    end = {h: systems.lambda_omega_solve(a, b, 20.0, t, 0.1, 1.0, h)[0][-1]
           for h in (0.04, 0.02, 0.01)}
    e1, e2 = np.max(np.abs(end[0.04] - end[0.01])), np.max(np.abs(end[0.02] - end[0.01]))
    assert np.log2(e1 / e2) > 3.5          # 4th order: (4^4 - 1)/(2^4 - 1) = 17, log2 = 4.09
    a2, b2 = systems._lambda_omega_ic(np.random.default_rng(0), 64, 20.0, 1)
    fine = systems.lambda_omega_solve(a2, b2, 20.0, t, 0.1, 1.0, 0.01)[0][-1]
    assert np.max(np.abs(fine[::2, ::2] - end[0.01])) < 1e-6   # smooth IC: resolved at 32
    # exact time derivative recorded with the state
    tt = np.arange(3) * 0.01
    u, v, ut, vt = systems.lambda_omega_solve(a, b, 20.0, tt, 0.1, 1.0, 0.0025)
    assert np.max(np.abs((u[2] - u[0]) / 0.02 - ut[1])) < 1e-3


@cap("PR-04")
def test_pde_scorer_on_known_coefficients(tmp_path):
    case = {"system": "burgers_nu", "seed": 3, "task": "discovery",
            "params": {"system": {"nus": [0.1, 0.3], "nx": 64, "nx_fine": 128, "n_steps": 11},
                       "method": {"mode": "independent"}}}
    prep = evaluate.prepare(case, tmp_path)
    assert prep["spec"]["kind"] == "pde" and prep["spec"]["n_members"] == 2
    fit = np.load(tmp_path / "fit.npz")
    assert fit["x_train"].shape == (2, 11, 64, 1) and fit["grid_0"].shape == (64,)
    assert "dx_test" not in np.load(tmp_path / "query.npz").files
    terms = [["pde", [1], [1], 0], ["pde", [0], [2], 0], ["pde", [1], [], -1]]
    coef = np.array([[-1.0, -1.0], [0.1, 0.3], [0.0, 1e-3]])          # (P, B*D) block-major
    np.savez(prep["spec"]["output_path"], coef=coef, terms_json=np.array(json.dumps(terms)),
             deriv_pred=prep["evaluator"]["dx_test"])
    m = evaluate.score(prep, {"status": "completed"})
    assert m["members"]["exact_recovery"] == [1.0, 0.0] and m["exact_recovery"] == 0.5
    assert m["deriv_nrmse"] == 0.0 and m["shared_model"] == 0.0
    shared = np.array([[-1.0], [0.2], [0.0]])
    np.savez(prep["spec"]["output_path"], coef=shared, terms_json=np.array(json.dumps(terms)))
    m = evaluate.score(prep, {"status": "completed"})
    assert m["shared_model"] == 1.0 and m["exact_recovery"] == 1.0 and m["coef_rel_error"] > 0
