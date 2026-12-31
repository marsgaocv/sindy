"""Saving delay and PDE models (format version 3): bitwise round trips, old files still load,
the library probe check also covers PDE libraries."""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import sindy
from sindy import io as sio

DATA = Path(__file__).parent / "data"


def _series(n=600, dt=0.02):
    t = dt * np.arange(n)
    return np.c_[np.sin(t) + 0.3 * np.sin(2.1 * t), np.cos(1.3 * t)]


def _heat(n=64):
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = np.arange(0, 2, 0.01)
    u = (np.exp(-0.1 * t)[:, None] * np.sin(x) + np.exp(-0.4 * t)[:, None] * np.cos(2 * x))
    return x, t, u[..., None]


@pytest.mark.parametrize("kw", [{"lags": 3}, {"lags": 3, "lag_step": 4},
                                {"lags": 2, "u": "controls"}])
def test_delay_round_trip_is_bitwise(tmp_path, kw):
    x = _series()
    kw = dict(kw)
    uu = None
    if kw.get("u") == "controls":
        uu = np.sin(0.7 * 0.02 * np.arange(len(x)))[:, None]
        kw["u"] = uu
    m = sindy.fit(x, 0.02, state_names=["a", "b"], **kw)
    m2 = sindy.load(sindy.save(m, tmp_path / "d.json"))
    assert type(m2) is type(m) and m2.lags == m.lags and m2.lag_step == m.lag_step
    assert m2.window_rows == m.window_rows and m2.dt == m.dt
    assert m2.state_names == ["a", "b"] and m2.term_names == m.term_names
    assert np.array_equal(m2.coefficients(), m.coefficients())
    assert np.array_equal(m2.support(), m.support())
    fu = None if uu is None else np.ones((41, 1))
    a, b = m.forecast(steps=40, u=fu), m2.forecast(steps=40, u=fu)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.t, b.t)
    w = x[:m.window_rows]
    su = None if uu is None else np.ones((20, 1))
    assert np.array_equal(m.simulate(w, steps=20, u=su).x, m2.simulate(w, steps=20, u=su).x)
    assert np.array_equal(m(x[:80], u=None if uu is None else uu[:80]),
                          m2(x[:80], u=None if uu is None else uu[:80]))
    assert m2.coefficients(as_dict=True) == m.coefficients(as_dict=True)
    assert str(m2) == str(m) and m2.summary() == m.summary()
    doc = json.loads((tmp_path / "d.json").read_text())
    assert doc["format_version"] == 3 and doc["kind"] == "delay"
    assert doc["delay"]["lag_step"] == m.lag_step and "newest first" in doc["delay"]["window"]


@pytest.mark.parametrize("lib", [sindy.PDELibrary(method="spectral"),
                                 sindy.PDELibrary(sindy.Polynomial(2, include_bias=False),
                                                  derivative_order=3, include_bias=True),
                                 sindy.WeakPDELibrary(n_windows=60, window=(21, 15))],
                         ids=["spectral", "fd3", "weak"])
def test_pde_round_trip_is_bitwise(tmp_path, lib):
    x, t, u = _heat()
    grid = sindy.Grid(x, periodic=True)
    m = sindy.fit(u, t, grid=grid, library=lib, optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-5))
    m2 = sindy.load(sindy.save(m, tmp_path / "p.json"))
    assert m2.grid == grid and m2.library == lib
    assert m2.term_names == m.term_names and m2.terms == m.terms
    assert np.array_equal(m2.coefficients(), m.coefficients())
    assert np.array_equal(m2(u), m(u))
    assert np.array_equal(m2.simulate(u[0], t[:50]).x, m.simulate(u[0], t[:50]).x)
    assert m2.field_info["form"] == m.field_info["form"]
    assert m2.summary() == m.summary()
    assert m2.score(u, t=t) == m.score(u, t=t)
    m3 = sindy.load(tmp_path / "p.json", library=lib)                  # probe passes
    assert np.array_equal(m3(u), m(u))


def test_pde_non_uniform_grid_and_two_channels(tmp_path):
    xs = np.sort(np.random.default_rng(0).uniform(0, 1, 40))
    t = np.linspace(0, 1, 30)
    u = np.stack([np.exp(-t)[:, None] * xs, np.exp(-2 * t)[:, None] * xs ** 2], axis=-1)
    m = sindy.fit(u, t, grid=sindy.Grid(xs), library=sindy.PDELibrary(derivative_order=1),
                  state_names=["a", "b"])
    m2 = sindy.load(sindy.save(m, tmp_path / "p.json"))
    assert m2.grid == m.grid and np.array_equal(m2(u), m(u))
    assert m2.state_names == ["a", "b"]


def test_probe_refuses_a_different_pde_library(tmp_path):
    x, t, u = _heat()
    lib = sindy.PDELibrary(method="spectral")
    m = sindy.fit(u, t, grid=sindy.Grid(x, periodic=True), library=lib,
                  optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-5))
    p = sindy.save(m, tmp_path / "p.json")
    with pytest.raises(ValueError, match="does not compute the same features"):
        sindy.load(p, library=lib.replace(method="finite_difference"))
    with pytest.raises(ValueError, match="library terms do not match"):
        sindy.load(p, library=lib.replace(derivative_order=1))


def test_custom_function_library_inside_a_pde_library(tmp_path):
    x, t, u = _heat()
    f = sindy.Custom([lambda v: v, lambda v: np.sin(v)], names=["{}", "sin({})"])
    lib = sindy.PDELibrary(f, method="spectral")
    m = sindy.fit(u, t, grid=sindy.Grid(x, periodic=True), library=lib,
                  optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-5))
    with pytest.warns(UserWarning, match="holds your own functions"):
        p = sindy.save(m, tmp_path / "p.json")
    with pytest.raises(ValueError, match="pass library= when loading"):
        sindy.load(p)
    assert np.array_equal(sindy.load(p, library=lib)(u), m(u))
    g = sindy.Custom([lambda v: v, lambda v: np.cos(v)], names=["{}", "sin({})"])
    with pytest.raises(ValueError, match="does not compute the same features"):
        sindy.load(p, library=sindy.PDELibrary(g, method="spectral"))


def test_ode_files_stay_version_2_and_old_files_still_load(tmp_path):
    t = np.linspace(0, 5, 501)
    m = sindy.fit(np.c_[np.exp(-t), np.exp(-2 * t)], t)
    doc = sio.to_dict(m)
    assert doc["format_version"] == 2 and "pde" not in doc and doc["kind"] == "continuous"
    m2 = sindy.load(sindy.save(m, tmp_path / "m.json"))
    assert np.array_equal(m2.coefficients(), m.coefficients())
    v3 = dict(doc, format_version=3, pde=None)        # a version-3 file of a plain model
    assert np.array_equal(sio.from_dict(v3).coefficients(), m.coefficients())
    v1 = sindy.load(DATA / "model_v1_m3.json")
    assert np.array_equal(v1.coefficients(), np.load(DATA / "model_v1_m3_expected_coef.npy"))
    with pytest.raises(ValueError, match=r"reads \[1, 2, 3\]"):
        sio.from_dict(dict(doc, format_version=4))


def test_unsupported_models_still_refuse(tmp_path):
    x = _series(300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = sindy.forecasting.DirectForecaster(horizons=[1, 2], lags=2).fit(x)
    with pytest.raises(NotImplementedError, match="DirectForecaster"):
        sindy.save(d, tmp_path / "d.json")


def test_tampered_delay_document_is_refused(tmp_path):
    m = sindy.fit(_series(), 0.02, lags=3, lag_step=2)
    doc = sio.to_dict(m)
    doc["delay"]["lag_step"] = 3
    with pytest.raises(ValueError, match="delay inputs do not match"):
        sio.from_dict(doc)
