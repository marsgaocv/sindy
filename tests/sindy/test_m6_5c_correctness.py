"""M6.5c correctness (docs/plans/M6.5.md §M6.5c): the ConstrainedSR3 blow-up rule for nearly
dependent rows (M6 re-review n-11, n-12; evidence research/m6_5/constraint_check.md)."""
import warnings

import numpy as np
import pytest

from sindy.optimizers import ConstrainedSR3, _COND_WARN, _blown_up, _forced_split

cap = pytest.mark.cap


def _design(eps=1e-13):
    """The R3 design (test_m6d_numerics._r3): Ξ_true with entries 1, -1, 2; two well-posed rows
    and a third row = row 0 + eps·g."""
    rng = np.random.default_rng(0)
    n, p, d = 200, 6, 2
    th = rng.normal(size=(n, p))
    xi = np.zeros((p, d))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    y = th @ xi + 1e-3 * rng.normal(size=(n, d))
    c = np.zeros((2, p * d))
    c[0, 0], c[0, 2], c[1, 3] = 1, 1, 1
    c3 = np.vstack([c, c[0] + eps * rng.normal(size=p * d)])
    return th, y, c3


def _fit(c, d, th, y, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, lam=1e-4, **kw).fit(th, y)


# ------------------------------------------------------------------ n-12
@cap("OPT-17", "C5")
def test_n12_blow_up_below_the_old_threshold_is_failed():
    """d3 = 1e-6 forces |Ξ| ≈ 1.8e6 (truth ≈ 2): 'converged' before M6.5c (‖Ξ‖ < 1/√eps × the
    least-squares fit); the fit is far worse than Ξ = 0, so it is now 'failed'."""
    th, y, c3 = _design()
    r = _fit(c3, np.array([0.0, 2.0, 1e-6]), th, y)
    assert np.abs(r.coef).max() > 1e6
    assert r.status.state == "failed" and not r.status.ok
    m = r.status.message
    assert "nearly dependent" in m and "x the scale" in m       # M7-R5: coefficient clause
    assert "drop near-duplicate rows or check constraint_rhs" in m


@cap("OPT-17", "C5")
def test_n12_large_blow_up_still_reported_by_magnitude():
    th, y, c3 = _design()
    r = _fit(c3, np.array([0.0, 2.0, 1.0]), th, y)
    assert r.status.state == "failed"
    assert "x the scale" in r.status.message      # M7-R5: one coefficient clause replaces both


@cap("OPT-17")
@pytest.mark.parametrize("eps", [1e-13, 1e-9])
def test_consistent_nearly_dependent_rows_are_not_failed(eps):
    th, y, c3 = _design(eps)
    r = _fit(c3, np.array([0.0, 2.0, 0.0]), th, y)
    assert r.status.state != "failed" and np.abs(r.coef).max() < 3


@cap("OPT-17")
def test_below_the_conditioning_gate_is_not_checked():
    """cond(C) ≈ 1e7 < 1/√eps: the constraints are determined to about 9 digits and the
    coefficients (1.8e6) are what they ask for; documented as outside the check."""
    th, y, c3 = _design(1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)        # no 'nearly dependent' warning
        r = ConstrainedSR3(constraint_lhs=c3, constraint_rhs=np.array([0.0, 2.0, 1.0]),
                           lam=1e-4).fit(th, y)
    assert np.abs(r.coef).max() > 1e6 and r.status.state != "failed"


# ------------------------------------------------------------------ n-11
@cap("OPT-17")
def test_n11_zero_data_consistent_rows_not_failed_and_no_inf_wording():
    th, y, c3 = _design()
    r = _fit(c3, np.array([0.0, 2.0, 0.0]), th, np.zeros_like(y))
    assert r.status.state != "failed" and "inf" not in r.status.message
    assert abs(r.coef[1, 1] - 2.0) < 1e-6


@cap("OPT-17")
def test_n11_zero_data_near_inconsistent_rows_failed_with_finite_ratio():
    th, y, c3 = _design()
    r = _fit(c3, np.array([0.0, 2.0, 1.0]), th, np.zeros_like(y))
    assert r.status.state == "failed"
    assert "inf" not in r.status.message and "x the scale" in r.status.message


# ------------------------------------------------------------------ the rule at its boundaries
def test_blown_up_boundaries():
    """M7-R5 rule (research/m6_5/constraint_check_v2.md §3) at each boundary, one ulp apart."""
    s, y, rho = 2.0, 10.0, 1e-3
    up, dn = 1 + 1e-12, 1 - 1e-12
    # coefficient clause: forced - rho strictly above the scale
    assert _blown_up((s + rho) * dn, rho, s) == ""
    assert _blown_up(s + rho, rho, s) == ""
    assert _blown_up((s + rho) * up, rho, s) == "coefficients"
    # fit clause: forced above rho, best constrained misfit strictly above 2·m_R + ||y|| + slack
    m_r, slack = 1.0, 1e-6
    lim = 2 * m_r + y + slack
    assert _blown_up(1.0, rho, s, lim, m_r, y, slack) == ""
    assert _blown_up(1.0, rho, s, lim * up, m_r, y, slack) == "fit"
    assert _blown_up(rho, rho, s, 1e30, m_r, y, slack) == ""          # forced within rounding
    assert _blown_up(rho * up, rho, s, 1e30, m_r, y, slack) == "fit"
    # zero scale (no data, no well-conditioned constraints): any forced component beyond
    # rounding counts
    assert _blown_up(1e-300, 0.0, 0.0) == "coefficients"
    assert _blown_up(0.0, 0.0, 0.0, 1.0, 0.0, 0.0) == ""


def test_forced_split_gate_is_one_over_sqrt_eps():
    """A square system C = [[1, 0], [1, δ]], solution ξ = (1, 3): with cond(C) just above
    1/√eps the second singular direction is weak and carries ≈ 3 of ξ; just below, it is
    strong. In both cases the two parts together are ‖ξ‖ = √10 (C⁺d = ξ)."""
    for factor, weak in ((1.01, True), (0.99, False)):
        lo, hi = 1e-12, 1e-6                       # bisect δ for cond(C_normalized) = target
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            c = np.array([[1.0, 0.0], [1.0, mid]])
            cn = c / np.linalg.norm(c, axis=1)[:, None]
            sv = np.linalg.svd(cn, compute_uv=False)
            lo, hi = (mid, hi) if sv[0] / sv[1] > _COND_WARN * factor else (lo, mid)
        c = np.array([[1.0, 0.0], [1.0, hi]])
        f, st = _forced_split(c, c @ np.array([1.0, 3.0]))
        assert abs(np.hypot(f, st) - np.sqrt(10)) < 1e-6
        assert (f > 2.9) == weak and (st > 2.9) != weak


@cap("OPT-17")
@pytest.mark.parametrize("a, b, nu, nc", [(1e-8, 1.0, 1.0, False), (1e6, 1e-6, 1e-12, True),
                                          (1.0, 1e6, 1e6, False), (1e-4, 1e-6, 1e-6, True)])
def test_rule_is_independent_of_units_and_nu(a, b, nu, nc):
    th, y, c3 = _design()
    for d3, fails in ((1e-6, True), (0.0, False)):
        d = np.array([0.0, 2.0, d3]) * b / a
        r = ConstrainedSR3(constraint_lhs=c3, constraint_rhs=d, nu=nu, lam=1e-4 * b ** 2,
                           normalize_columns=nc)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            st = r.fit(th * a, y * b).status.state
        assert (st == "failed") == fails, (a, b, nu, nc, d3, st)



# ------------------------------------------------------------------ M7-R5 (constraint_check_v2.md)
def _collinear(c, rng_seed=1):
    """The R3 design with column 5 = column 4 + c·noise (two nearly collinear library columns)."""
    th, y, _ = _design()
    rng = np.random.default_rng(rng_seed)
    th = th.copy()
    th[:, 5] = th[:, 4] + c * rng.normal(size=th.shape[0])
    xi = np.zeros((6, 2))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    y = th @ xi + (y - _design()[0] @ xi)
    base = np.zeros((2, 12))
    base[0, 0], base[0, 2], base[1, 3] = 1, 1, 1
    return th, y, base


@cap("OPT-17", "C5")
@pytest.mark.parametrize("c, eps, delta", [(1e-3, 1e-10, 1e-6), (1e-6, 1e-10, 1e-6),
                                           (1e-6, 1e-10, 1e-4), (1e-6, 1e-12, 1e-6)])
def test_m7_r5_reviewer_probe_is_failed(c, eps, delta):
    """M7-R5 probe: the weak direction e40 − e50 lies near the null space of Θ, so the forced
    blow-up (max|Ξ| 5e3..5e5, truth ≈ 2) hardly changes the fit; the M6.5c rule reported rows
    2-4 as converged."""
    th, y, base = _collinear(c)
    w = np.zeros(12)
    w[8], w[10] = 1, -1
    cm = np.vstack([base, base[0] + eps * w])
    r = _fit(cm, np.array([0.0, 2.0, delta]), th, y)
    assert np.abs(r.coef).max() > 1e3
    assert r.status.state == "failed" and "x the scale" in r.status.message


@cap("OPT-17", "C5")
def test_m7_r5_fit_clause_when_collinearity_inflates_the_scale():
    """c = 1e-6 inflates the least-squares fit along e4 − e5 (max|ξ| ≈ 49, truth 2); the rows force
    ξ00 − ξ20 = 10, a direction well represented by Θ: below S, so the coefficient clause stays
    silent, but the best attainable fit gets worse by more than ‖y‖ + m_R."""
    th, y, base = _collinear(1e-6)
    w = np.zeros(12)
    w[0], w[4] = 1, -1
    cm = np.vstack([base, base[0] + 1e-10 * w])
    r = _fit(cm, np.array([0.0, 2.0, 1e-9]), th, y)
    assert r.status.state == "failed" and "best attainable fit" in r.status.message
    ok = _fit(cm, np.array([0.0, 2.0, 0.0]), th, y)            # consistent: not failed
    assert ok.status.state != "failed"


@cap("OPT-17")
@pytest.mark.parametrize("nc", [False, True])
def test_m7_r5_decision_does_not_depend_on_column_scales(nc):
    """Columns scaled by 1e-6..1e6 (truth rescaled): the same constraint system in
    column-normalized units gives the same decision with and without normalize_columns."""
    th0, y, c3 = _design()
    k = 10.0 ** np.array([-6, -3, 0, 0, 3, 6])
    th = th0 * k
    cn = np.repeat(np.linalg.norm(th, axis=0), 2)
    cn0 = np.repeat(np.linalg.norm(th0, axis=0), 2)
    cm = c3 / cn0 * cn                    # c3 acts on ξ̃ = ξ·‖θ‖ of the unscaled design
    xi = np.zeros((6, 2))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    xt = (xi * np.linalg.norm(th0, axis=0)[:, None]).ravel()
    for d3, fails in ((c3[2] / cn0 @ xt, False), (c3[2] / cn0 @ xt + 1e-6, True)):
        d = np.array([c3[0] / cn0 @ xt, c3[1] / cn0 @ xt, d3])
        r = _fit(cm, d, th, y, normalize_columns=nc)
        assert (r.status.state == "failed") == fails, (d3, r.status.state)
