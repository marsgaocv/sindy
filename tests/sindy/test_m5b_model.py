"""M5b: SINDy on PDE fields in the three trajectory modes, the space/time swap, unsupported
combinations (PDE-01, PDE-07, PDE-08, PDE-M1, DAT-09, PR-02, PR-04). Tiny grids."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy
from sindy.pde import Grid

from test_m5b_libraries import advdiff

cap = pytest.mark.cap


def burgers(nu, c=0.0, w=1.0, nx=64, L=10.0, nt=41, T=2.0):
    """Viscous Burgers u_t = -u u_x + nu u_xx, periodic, pseudo-spectral (2/3 dealiased)."""
    x = -L / 2 + L * np.arange(nx) / nx
    k = 2 * np.pi * np.fft.rfftfreq(nx, d=L / nx)
    mask = np.abs(k) < (2 / 3) * k.max()

    def rhs(_t, z):
        uh = z[:k.size] + 1j * z[k.size:]
        u = np.fft.irfft(uh, n=nx)
        ux = np.fft.irfft(1j * k * uh, n=nx)
        d = -np.fft.rfft(u * ux) * mask - nu * k ** 2 * uh
        return np.concatenate([d.real, d.imag])
    uh0 = np.fft.rfft(np.exp(-((x - c) / w) ** 2))
    t = np.linspace(0, T, nt)
    s = solve_ivp(rhs, (0, T), np.concatenate([uh0.real, uh0.imag]), t_eval=t, method="DOP853",
                  rtol=1e-11, atol=1e-12)
    u = np.fft.irfft(s.y[:k.size] + 1j * s.y[k.size:], n=nx, axis=0).T
    return Grid(x, periodic=True), t, u[..., None]


LIB = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 2, method="spectral")
OPT = sindy.STLSQ(threshold=0.05, alpha=1e-6)
DIFF = sindy.FiniteDifference(order=4)


def selected(m, trajectory=None):
    s = m.support() if trajectory is None else m.support()[trajectory]
    return set(np.array(m.term_names)[s[:, 0]])


@cap("PDE-01", "PDE-07")
def test_burgers_recovered_and_summary():
    g, t, u = burgers(0.2)
    m = sindy.SINDy(LIB, OPT, DIFF).fit(u, dt=t[1] - t[0], grid=g)
    assert selected(m) == {"u u_x", "u_xx"}
    c = dict(zip(m.term_names, m.coefficients()[:, 0]))
    assert abs(c["u u_x"] + 1) < 2e-3 and abs(c["u_xx"] - 0.2) < 2e-3
    assert m.grid == g and m.field_info["form"] == "strong" and m.field_info["n_rows"] == [41 * 64]
    assert "u u_x" in m.summary() and m.score(u, dt=t[1] - t[0]) > 0.999


@cap("PR-02", "PDE-01", "PDE-08", "C3")
@pytest.mark.parametrize("weak", [False, True])
def test_shared_support_with_varying_viscosity(weak):
    """Burgers with nu = 0.15, 0.25, 0.4 per trajectory: shared support {u u_x, u_xx} with
    per-trajectory coefficients; the shared mode fits one (wrong for all) viscosity."""
    nus = (0.15, 0.25, 0.4)
    data = [burgers(nu, c=c) for nu, c in zip(nus, (-1.0, 0.0, 1.0))]
    g, t = data[0][0], data[0][1]
    us = [d[2] for d in data]
    lib = sindy.WeakPDELibrary(sindy.Polynomial(2, include_bias=False), 2, n_windows=80,
                               window=(21, 21), method="spectral") if weak else LIB
    m = sindy.SINDy(lib, OPT, DIFF).fit(us, dt=t[1] - t[0], grid=g, mode="shared_support")
    assert m.coefficients().shape == (3, len(m.term_names), 1)
    for i, nu in enumerate(nus):
        assert selected(m, i) == {"u u_x", "u_xx"}
        c = dict(zip(m.term_names, m.coefficients()[i, :, 0]))
        assert abs(c["u_xx"] - nu) < 5e-3 and abs(c["u u_x"] + 1) < 1e-2, (i, c)
    sh = sindy.SINDy(lib, OPT, DIFF).fit(us, dt=t[1] - t[0], grid=g)
    c = dict(zip(sh.term_names, sh.coefficients()[:, 0]))
    # no single viscosity fits all: the pooled model is not any of the true equations
    assert selected(sh) != {"u u_x", "u_xx"} or all(abs(c["u_xx"] - nu) > 0.02 for nu in nus)
    pred = m.predict_derivative(np.stack(us))
    assert pred.shape == (3,) + us[0].shape


@cap("PDE-01", "PR-04", "C3")
@pytest.mark.parametrize("weak", [False, True])
def test_independent_equals_separate_fits_and_permutes(weak):
    fields = [advdiff(nx=48, nt=41, c=c, nu=nu)[2] for c, nu in ((0.5, 0.1), (-0.3, 0.2),
                                                                  (1.0, 0.05))]
    g, t = advdiff(nx=48, nt=41)[:2]
    lib = sindy.WeakPDELibrary(sindy.Polynomial(2, include_bias=False), 2, n_windows=40,
                               window=(15, 17)) if weak else LIB
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.02, alpha=0.0), DIFF)
    ind = m.fit(fields, dt=t[1] - t[0], grid=g, mode="independent").coefficients()
    for i, f in enumerate(fields):
        solo = m.fit(f, dt=t[1] - t[0], grid=g).coefficients()
        assert np.array_equal(ind[i], solo)
    perm = [2, 0, 1]
    ind_p = m.fit([fields[i] for i in perm], dt=t[1] - t[0], grid=g,
                  mode="independent").coefficients()
    assert np.array_equal(ind_p, ind[perm])


@cap("DAT-09", "PDE-01", "C1")
def test_space_time_swap_is_detected_or_visibly_wrong():
    g, t, u = burgers(0.2)                              # (T=41, X=64, 1)
    dt = t[1] - t[0]
    swapped = np.swapaxes(u, 0, 1)                      # (X, T, 1): PySINDy's layout
    with pytest.raises(ValueError, match="swapped.*to_canonical"):
        sindy.SINDy(LIB, OPT, DIFF).fit(swapped, dt=dt, grid=g)
    # a square field passes the shape check, but the swap gives a visibly wrong model
    g2, t2, u2 = burgers(0.2, nt=64, T=3.15)
    good = sindy.SINDy(LIB, OPT, DIFF).fit(u2, dt=t2[1] - t2[0], grid=g2)
    assert selected(good) == {"u u_x", "u_xx"}
    gs = Grid(np.arange(64) * (t2[1] - t2[0]), periodic=True)          # time taken as space
    bad = sindy.SINDy(sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 2), OPT,
                      DIFF).fit(np.swapaxes(u2, 0, 1), dt=g2.spacing[0], grid=gs)
    assert selected(bad) != {"u u_x", "u_xx"} or bad.score(np.swapaxes(u2, 0, 1),
                                                           dt=g2.spacing[0]) < 0.9
    # and the canonical reorder restores the right model
    fixed = sindy.SINDy(LIB, OPT, DIFF).fit(sindy.pde.to_canonical(swapped, "xtc"), dt=dt, grid=g)
    assert selected(fixed) == {"u u_x", "u_xx"}


@cap("PDE-01")
def test_time_sampling_options():
    g, t, u, ut = advdiff(nx=32, nt=61)
    lib = sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), 2, method="spectral")
    opt = sindy.STLSQ(threshold=0.02, alpha=0.0)
    a = sindy.SINDy(lib, opt, DIFF).fit(u, t=t, grid=g).coefficients()
    b = sindy.SINDy(lib, opt, DIFF).fit(u, dt=t[1] - t[0], grid=g).coefficients()
    assert np.allclose(a, b, rtol=1e-12)
    keep = np.sort(np.r_[0, 60, 1 + np.random.default_rng(0).choice(59, 40, replace=False)])
    irr = sindy.SINDy(lib, opt, sindy.FiniteDifference(order=4)).fit(u[keep], t=t[keep], grid=g)
    assert irr.status.irregular == (0,) and np.allclose(irr.coefficients()[[1, 2], 0],
                                                        [-0.7, 0.15], atol=5e-3)
    sm = sindy.SINDy(lib, opt, sindy.SmoothedFiniteDifference(window_length=9)).fit(
        u, dt=t[1] - t[0], grid=g)
    assert sm.status.regressed_on_smoothed and sm.predict_derivative(u).shape == u.shape
    drop = sindy.SINDy(lib, opt, sindy.FiniteDifference(boundary="drop")).fit(u, dt=t[1] - t[0],
                                                                              grid=g)
    assert drop.status.n_dropped == 2 * 32


@cap("PDE-07", "PDE-M1", "C7")
def test_unsupported_combinations_raise_actionable_errors():
    g, t, u, ut = advdiff(nx=16, nt=11)
    m = sindy.SINDy(sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), 1,
                                     method="spectral"), sindy.STLSQ(threshold=0.01))
    m.fit(u, dt=0.1, grid=g)
    with pytest.raises(NotImplementedError, match="method-of-lines"):
        m._rollout(u[0], steps=3)
    with pytest.raises(NotImplementedError, match="method-of-lines"):
        m.rhs()
    with pytest.raises(NotImplementedError, match="PDE"):
        sindy.save(m, "/dev/null")
    with pytest.raises(NotImplementedError, match="controls"):
        m.fit(u, dt=0.1, grid=g, u=np.zeros((11, 1)))
    with pytest.raises(NotImplementedError, match="sample_weight"):
        m.fit(u, dt=0.1, grid=g, sample_weight=np.ones(11))
    with pytest.raises(ValueError, match="x_dot cannot be combined with a weak"):
        sindy.SINDy(sindy.WeakPDELibrary(window=5, p=2, derivative_order=1)).fit(
            u, dt=0.1, grid=g, x_dot=ut)
    with pytest.raises(ValueError, match="needs PDE field data"):
        sindy.model.DiscreteSINDy(sindy.PDELibrary()).fit(np.zeros((5, 2)))
    with pytest.raises(ValueError, match="spectral derivatives need a periodic axis"):
        sindy.SINDy(sindy.PDELibrary(method="spectral")).fit(u, dt=0.1, grid=Grid(g.coords[0]))
    with pytest.raises(ValueError, match="fitted on a 1-D grid"):
        m.predict_derivative(np.zeros((2, 16, 4, 1)), grid=Grid(g.coords[0], np.arange(4.0)))
