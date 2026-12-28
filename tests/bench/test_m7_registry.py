"""M7 registry completion (plan 8.2; docs/bench/SYSTEMS.md).

* Systems added at M7 (lorenz96, fitzhugh_nagumo, henon_heiles, kdv, kuramoto_sivashinsky):
  registry record, truth reproduces the generator's vector field on clean data, refinement
  (tolerance / step / resolution) and reference checks against independent computations.
  Numbers: results/reports/m7_registry_verification.json (sindy-bench/tools/m7_registry_verify.py).
* Every system that existed at checkpoint/m6-verified generates bit-identical data:
  tests/bench/data/registry_hashes_m6.json was computed from a checkout of that tag with
  sindy-bench/tools/registry_hashes.py.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
from sindy_bench import evaluate, systems  # noqa: E402
from sindy_bench import registry_checks as R  # noqa: E402

_spec = importlib.util.spec_from_file_location("registry_hashes",
                                               ROOT / "sindy-bench" / "tools" / "registry_hashes.py")
registry_hashes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(registry_hashes)

NEW = ("lorenz96", "fitzhugh_nagumo", "henon_heiles", "kdv", "kuramoto_sivashinsky")
EXPECTED = json.loads((ROOT / "tests" / "bench" / "data" / "registry_hashes_m6.json").read_text())
FAST_OLD = ("oscillator", "henon", "forced_oscillator", "pendulum", "hopf_mu")


# ----------------------------------------------------------------------------- existing systems
def test_existing_registry_names_are_all_present():
    assert set(EXPECTED["hashes"]) <= set(systems.REGISTRY)
    assert set(systems.REGISTRY) - set(EXPECTED["hashes"]) == set(NEW)
    assert systems.GENERATOR_VERSION == EXPECTED["generator"] == "gen-v1"


@pytest.mark.parametrize("name", FAST_OLD)
def test_existing_fast_systems_bit_identical_to_m6_tag(name):
    got = registry_hashes.array_hash(systems.generate(name, 0))
    assert got == EXPECTED["hashes"][name]["seed=0"]


@pytest.mark.slow
def test_every_existing_system_bit_identical_to_m6_tag():
    got = registry_hashes.compute(systems, sorted(EXPECTED["hashes"]))
    assert got == EXPECTED["hashes"]


# ----------------------------------------------------------------------------- records
@pytest.mark.parametrize("name", NEW)
def test_new_system_record_is_complete(name):
    s = systems.REGISTRY[name]
    assert s.kind in ("ode", "pde") and s.dim == len(s.state_names)
    assert s.truth and s.description and s.known_limitations and s.tasks
    assert all(abs(c) > 0 for c in s.truth.values())
    assert all(0 <= i < s.dim for i, _ in s.truth)
    if s.kind == "ode":
        assert set(s.tasks) == {"discovery", "forecasting", "timing"}
        assert all(len(e) == s.dim for _, e in s.truth)
        assert s.defaults["rtol"] == s.defaults["atol"] == 1e-12
    else:
        assert s.tasks == ["discovery"] and s.member_truth(s.defaults) == [s.truth]
        assert all(t[0] == "pde" and len(t) == 4 for _, t in s.truth)


def test_lorenz96_truth_structure():
    tr = systems.REGISTRY["lorenz96"].truth
    assert len(tr) == 24 and systems.REGISTRY["lorenz96"].dim == 6
    e = lambda *idx: tuple(int(j in idx) for j in range(6))          # noqa: E731
    assert tr[(0, e(1, 5))] == 1.0 and tr[(0, e(4, 5))] == -1.0      # (x1 - x4) x5 - x0 + F
    assert tr[(0, e(0))] == -1.0 and tr[(0, (0,) * 6)] == 8.0
    assert systems._lorenz96_system(5).name == "lorenz96_n5"         # dimension studies
    assert len(systems._lorenz96_system(5).truth) == 20


@pytest.mark.parametrize("name", NEW)
def test_new_systems_shapes_seeds_and_splits(name):
    s = systems.REGISTRY[name]
    p = dict(s.defaults)
    small = {"n_steps": 21} if s.kind == "ode" else {"n_steps": 3}
    a = systems.generate(name, 11, small)
    b = systems.generate(name, 11, small)
    c = systems.generate(name, 12, small)
    T = small["n_steps"]
    for split in ("train", "valid", "test"):
        x = a[f"x_{split}"]
        n_b = p[f"n_{split}"] if s.kind == "ode" else p["n_members"]
        shape = (n_b, T, s.dim) if s.kind == "ode" else (n_b, T, p["n"], 1)
        assert x.shape == shape and a[f"dx_{split}"].shape == shape
        assert np.all(np.isfinite(x)) and np.array_equal(x, b[f"x_{split}"])
        assert not np.array_equal(x, c[f"x_{split}"])
    assert not np.array_equal(a["x_train"], a["x_valid"])          # split-specific IC streams
    if s.kind == "pde":
        assert a["grid_0"].shape == (p["n"],) and a["periodic"].tolist() == [True]
        assert np.isclose(a["grid_0"][1] - a["grid_0"][0], p["L"] / p["n"])


def test_new_systems_through_bench_prepare(tmp_path):
    prep = evaluate.prepare({"system": "kdv", "seed": 5, "task": "discovery",
                             "params": {"system": {"n_steps": 3}}}, tmp_path / "k")
    assert prep["spec"]["kind"] == "pde" and prep["truth"] == [systems.REGISTRY["kdv"].truth]
    assert "dx_test" not in np.load(tmp_path / "k" / "query.npz").files
    prep = evaluate.prepare({"system": "henon_heiles", "seed": 5, "task": "forecasting",
                             "params": {"system": {"n_steps": 50}}}, tmp_path / "h")
    assert prep["spec"]["dim"] == 4 and prep["truth"] == systems.REGISTRY["henon_heiles"].truth


# ----------------------------------------------------------------------------- truth = generator
@pytest.mark.parametrize("name", [pytest.param("lorenz96", marks=pytest.mark.standard),
                                  "fitzhugh_nagumo", "henon_heiles"])
def test_ode_truth_reproduces_generator_vector_field(name):
    r = R.ode_truth_residual(name)
    assert r["max_abs_residual"] < 1e-12 * max(1.0, r["max_abs_dx"])


@pytest.mark.standard
@pytest.mark.parametrize("name", list(R.PDE_SYSTEMS))
def test_pde_truth_reproduces_generator_vector_field(name):
    # spectral derivatives of the subsampled output field: also proves the output grid resolves
    # the highest declared derivative (u_xxx for KdV, u_xxxx for KS)
    assert R.pde_truth_residual(name)["rel_residual"] < 1e-5


def test_pde_truth_is_representable_in_the_package_pde_library():
    sys.path.insert(0, str(ROOT / "src"))
    import sindy
    spec = importlib.util.spec_from_file_location(
        "sindy_candidate_m7", ROOT / "sindy-bench" / "adapters" / "sindy_candidate.py")
    cand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand)
    for name, order in (("kdv", 3), ("kuramoto_sivashinsky", 4)):
        lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=order)
        terms = {evaluate._canon_pde(cand._canon_pde_term(t, 1)) for t in lib.terms(1, 1)}
        assert {t for _, t in systems.REGISTRY[name].truth} <= terms
        lib_low = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False),
                                   derivative_order=order - 1)
        low = {evaluate._canon_pde(cand._canon_pde_term(t, 1)) for t in lib_low.terms(1, 1)}
        assert not {t for _, t in systems.REGISTRY[name].truth} <= low   # order is necessary


# ----------------------------------------------------------------------------- reference checks
@pytest.mark.standard
def test_lorenz96_energy_budget_identity():
    r = R.lorenz96_energy_budget()
    assert r["rel_mismatch"] < 1e-7 and abs(r["delta_E"]) > 1.0


def test_lorenz96_fixed_point_and_independent_formula():
    x = np.full(6, 8.0)
    assert np.all(systems._lorenz96_rhs(0.0, x, 8.0) == 0.0)
    z = np.random.default_rng(3).normal(size=6) * 4
    loop = np.array([(z[(i + 1) % 6] - z[i - 2]) * z[i - 1] - z[i] + 8.0 for i in range(6)])
    assert np.allclose(systems._lorenz96_rhs(0.0, z, 8.0), loop, rtol=0, atol=1e-13)


def test_fitzhugh_nagumo_unstable_equilibrium():
    r = R.fhn_fixed_point()
    assert r["n_real_roots"] == 1 and r["rhs_norm"] < 1e-14 and r["truth_norm"] < 1e-14
    assert r["jacobian_trace"] > 0 and r["jacobian_det"] > 0       # unstable focus -> limit cycle
    v = systems.generate("fitzhugh_nagumo", 0)["x_train"][0, 2000:, 0]
    assert v.max() > 1.5 and v.min() < -1.5                         # relaxation oscillation


def test_henon_heiles_energy_is_conserved_and_bounded():
    r = R.henon_heiles_energy_drift()
    assert r["max_abs_energy_drift"] < 1e-10
    assert all(0.08 <= e <= 0.14 for e in r["initial_energies"])     # E < 1/6: bounded orbits


def test_kdv_exact_soliton_reference():
    r = R.kdv_soliton_reference()
    assert r["max_abs_err"] < 1e-9 and r["ut_max_abs_err_final"] < 1e-6


@pytest.mark.standard
def test_kdv_invariants_conserved():
    inv = R.kdv_invariants()
    assert all(v["max_abs_drift"] < 1e-10 for v in inv.values())
    assert inv["mass"]["initial"] > 1.0


def test_complex_etdrk4_coefficients_match_real_ones_for_real_operator():
    k, lin, _, _ = systems.pde1d_spectral_ops("ks", 64, 32 * np.pi)
    a = systems.etdrk4_coefficients(lin, 0.0125)
    b = systems.etdrk4_coefficients_complex(lin, 0.0125)
    assert all(np.allclose(x, y, rtol=1e-12, atol=1e-15) for x, y in zip(a, b))


@pytest.mark.slow
def test_ks_matches_second_integrator():
    r = R.ks_second_integrator()
    assert r["max_abs_diff"] < 1e-7 and r["mean_drift_generated"] < 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("name", R.ODE_SYSTEMS)
def test_ode_matches_implicit_integrator(name):
    assert R.ode_second_integrator(name)["max_abs_diff"] < 1e-9


# ----------------------------------------------------------------------------- refinement
@pytest.mark.slow
@pytest.mark.parametrize("name", R.ODE_SYSTEMS)
def test_ode_tolerance_refinement(name):
    r = R.ode_refinement(name)
    e = r["max_abs_dev_vs_ref"]
    assert all(a > b for a, b in zip(e, e[1:]))                     # converges as tol tightens
    assert all(5 < q < 30 for q in r["decade_ratios"])              # ~10x per decade
    assert r["default_rel_dev"] < 1e-8                              # achieved error at 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("name", list(R.PDE_SYSTEMS))
def test_pde_etdrk4_step_refinement_is_fourth_order(name):
    r = R.pde_time_refinement(name)
    assert all(3.5 < q < 4.6 for q in r["observed_orders"])
    assert r["default_rel_dev"] < 1e-5


@pytest.mark.slow
@pytest.mark.parametrize("name", list(R.PDE_SYSTEMS))
def test_pde_resolution_refinement(name):
    assert R.pde_space_refinement(name)["rel_diff"] < 1e-9
