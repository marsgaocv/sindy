"""M5 link validation for the M5 PDE capabilities (REPLAY_RECONCILIATION_M5.md section 4).

The manual verdicts below were made by reading each v2.1.0 test body (lines cited). Run on the
outcomes.jsonl of a replay to measure the precision / recall of its effective links:

    python research/upstream/link_validation_m5.py results/replay/20261227-131315/outcomes.jsonl
    # (+ two output paths: validation records, override lines; used once to write
    #  test_link_validation_m5.jsonl and the M5 lines of test_link_overrides.jsonl)

The sample is every non-notebook test whose effective or inventory link names an M5 PDE
capability, plus every test a source scan flags (PDE classes, grids, axis=, PDE fixtures).
"""
import collections
import json
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2]) + "/"
RUN = sys.argv[1]            # outcomes.jsonl of the run whose effective links are validated
P = ['DAT-09','DAT-10','DIF-08','DIF-10','PDE-01','PDE-02','PDE-03','PDE-04','PDE-06','PDE-07',
     'PDE-08','PDE-09','PDE-11','PDE-M1','PDE-M2','PDE-M4']
D, F, PY = "test/test_differentiation.py::", "test/test_feature_library.py::", "test/test_pysindy.py::"
# truth: M5 PDE capabilities each test exercises (read from the v2.1.0 test bodies), the lines
# cited, and non-M5 wrong links found along the way (removed by the same correction)
LAYOUT = "DAT-09: the data carry spatial axes in PySINDy's (*spatial, time, coord) layout"
T = {}
def t(nid, caps, why, remove_other=()):
    T[nid] = (set(caps), why, list(remove_other))
t(D+"test_centered_difference_hot", ["DIF-10"], "FD(order 1/2, d) and SpectralDerivative(d) on 2-D (100, 2) data, t=dt vs t array (L169-195); time axis 0, no spatial layout")
t(D+"test_centered_difference_hot_axis", ["DAT-09", "DIF-10"], "FD and SpectralDerivative with axis=-2 on (8, 8, 1000, 2) (L363-389)")
t(D+"test_centered_difference_noaxis_vs_axis", ["DAT-09"], "FD(axis=-2) on (8, 8, 1000, 2) against per-point FD (L392-420)")
t(D+"test_centered_difference_xy_yx", ["DAT-09"], "FD along spatial axes 0 and 1 of a (100, 50, 2) field (L153-166); not periodic")
t(D+"test_methods_store_smoothed_x_[method3]", ["DIF-10"], "SpectralDerivative() stores smoothed_x_ (L15-29)")
t(D+"test_nd_differentiation[FiniteDifference-kwargs1]", ["DAT-09"], "FD(axis=-2) on a 3-D (2, 3, 2) array (L423-441)")
t(D+"test_nd_differentiation[SmoothedFiniteDifference-kwargs2]", ["DAT-09"], "SmoothedFD(axis=-2) on a 3-D (2, 3, 2) array (L423-441)")
t(D+"test_nd_differentiation[SpectralDerivative-kwargs3]", ["DAT-09", "DIF-10"], "SpectralDerivative(axis=-2) on a 3-D (2, 3, 2) array (L423-441): the axis convention is under test as for the FD parameters")
t(D+"test_spectral_derivative_1d", ["DIF-08", "DIF-10"], "SpectralDerivative on 2 sin(t) and FD(order=2, periodic=True) endpoint agreement (L107-114)")
t(D+"test_spectral_derivative_2d", ["DIF-08", "DIF-10"], "same on (1000, 2) (L123-130)")
for p in ["data_derivative_1d-derivative_kws0","data_derivative_1d-derivative_kws2","data_derivative_1d-derivative_kws4","data_derivative_1d-derivative_kws6","data_derivative_1d-derivative_kws8","data_derivative_2d-derivative_kws1","data_derivative_2d-derivative_kws3","data_derivative_2d-derivative_kws5","data_derivative_2d-derivative_kws7","data_derivative_2d-derivative_kws9"]:
    t(D+f"test_wrapper_equivalence_with_dxdt[{p}]", [], "scan hit on dxdt(axis=0): SINDyDerivative vs derivative.dxdt on 1-D/2-D data, no PDE capability (L285-298)")
t(F+"test_1D_pdes", ["PDE-01", "PDE-02", "DAT-09"], "PDELibrary(Poly2, derivative_order=4, spatial_grid, include_bias=True) fitted through SINDy on a (100, 100, 1) field (L668-676); " + LAYOUT)
t(F+"test_1D_weak_pdes", ["PDE-08", "PDE-11", "DAT-09"], "WeakPDELibrary(spatiotemporal_grid, H_xt=2, include_bias) fitted through SINDy on a (10, 10, 1) field (L679-694): the weak target -int u phi_t (PDE-11) is the regression target; " + LAYOUT)
t(F+"test_change_in_data_shape[ode_library]", ["PDE-01"], "gridless PDELibrary(Poly2) fit on Lorenz, transform(x[:, 1:]) raises (L250-264)")
t(F+"test_change_in_data_shape[pde_library]", ["PDE-01"], "PDELibrary(spatial_grid=t, order 4) fit on Lorenz, transform(x[:, 1:]) raises (L250-264); data are (T, D), no spatial layout")
for p in ["ConcatLibrary","FourierLibrary","LazyFixture0","LazyFixture1","LazyFixture2","LazyFixture4","PolynomialLibrary0","PolynomialLibrary1"]:
    t(F+f"test_fit_transform[{p}]", [], "scan hit (ode_library in the shared parameter list); this parameter is not a PDE library (L223-242)")
t(F+"test_fit_transform[LazyFixture3]", ["PDE-01"], "parameter LazyFixture3 = ode_library (gridless PDELibrary) fit_transform on Lorenz (L223-242)")
t(F+"test_form_pde_library", ["PDE-01"], "PDELibrary(function_library=Poly3) construction (L43-47)")
t(F+"test_generalized_library_pde", ["PDE-01", "PDE-02", "DAT-09"], "GeneralizedLibrary[Poly, Fourier, PDELibrary(order 2, include_bias)] fitted on a (100, 100, 1) field (L536-559)")
t(F+"test_generalized_library_weak_pde", ["PDE-08", "PDE-11", "DAT-09"], "GeneralizedLibrary of two WeakPDELibrary fitted on a (100, 100, 1) field (L562-590): weak target (PDE-11); " + LAYOUT)
for p in ["test_get_feature_names[ode_library]", "test_not_fitted[ode_library]", "test_output_shape[ode_library-9]"]:
    t(F+p, ["PDE-01"], "gridless PDELibrary (ode_library fixture) on Lorenz")
t(F+"test_not_fitted[pde_library]", ["PDE-01"], "PDELibrary(spatial_grid=t) transform before fit raises NotFittedError")
t(F+"test_parameterized_library", ["PDE-01", "PDE-08", "PDE-11", "DAT-09"], "ParameterizedLibrary over PDELibrary / WeakPDELibrary, fields with u (L593-658); weak target (PDE-11); " + LAYOUT)
for k, extra in [(0, True), (1, True), (2, True), (3, False), (4, True), (5, True)]:
    t(F+f"test_pde_library_bad_parameters[params{k}]", ["PDE-01"], "PDELibrary constructor ValueError (L88-101; derivative_order without spatial_grid, grid with order 0, order -1); include_bias/include_interaction (PDE-02), multiindices (PDE-03) and temporal_grid/implicit_terms (IMP-04) are not passed: symbol-overlap false positives",
      ["IMP-04"] if extra else [])
for k in range(8):
    other = {0: ["IMP-05", "PDE-10"], 4: ["IMP-05", "PDE-10"], 6: ["UTL-01"], 7: ["UTL-01"]}.get(k, [])
    t(F+f"test_weak_pde_library_bad_parameters[params{k}]", ["PDE-08"], "WeakPDELibrary constructor ValueError (L104-133; p < 0, H_xt <= 0 or >= L/2, K < 0, no grid); multiindices/diff options (PDE-09), implicit_terms (IMP-05), deprecated options (PDE-10) and AxesArray (UTL-01) are not used: false positives", other)
t("test/test_optimizers/test_optimizers.py::test_normalize_columns", [], "scan hit on axis=; ODE optimizer test")
for p in ["False", "True"]:
    t(f"test/test_optimizers/test_trapping.py::test_trapping_constraints[{p}]", [], "scan hit on axis=; trapping constraints")
for p in ["data_lorenz_c_1d", "data_lorenz_c_2d"]:
    t(f"test/test_sindyc.py::test_simulate_with_interp[{p}]", [], "scan hit on axis=; control interpolation")
for p in ["test_bad_concat", "test_concat_out", "test_n_elements", "test_reduce_mean_noinf_recursion", "test_ufunc_override"]:
    t(f"test/utils/test_axes.py::{p}", [], "scan hit on axis=; AxesArray internals (UTL-01), not the field layout")
t(PY+"test_data_shapes", ["DAT-09", "DAT-10"], "SINDy().fit(ones) with ndim 1..5 (L537-550): >= 3-D arrays are fields in the (*spatial, time, coord) layout with a plain library (DAT-10)")
t(PY+"test_diffusion_pde", ["PDE-01", "PDE-08", "PDE-11", "DAT-09"], "PDELibrary and WeakPDELibrary(K=100) fitted on a list of (25, 25, 1) fields (L553-581); weak target (PDE-11)")
t(PY+"test_score_pde", ["PDE-01", "PDE-02", "PDE-07", "PDE-08", "PDE-11", "DAT-09"], "PDELibrary(order 4, include_bias) and WeakPDELibrary models scored (L251-281): score predicts grid-shaped (PDE-07); the weak fit uses the weak target (PDE-11)")

rows = {json.loads(l)["nodeid"]: json.loads(l) for l in open(RUN)}
tests = {json.loads(l)["nodeid"]: json.loads(l) for l in open(ROOT + "research/upstream/tests.jsonl")}
ovs = [json.loads(l) for l in open(ROOT + "research/upstream/test_link_overrides.jsonl")]
def override_for(nid):
    hits = [o for o in ovs if nid == o["match"] or ("[" not in o["match"] and nid.split("[")[0] == o["match"])]
    ex = [o for o in hits if o["match"] == nid]
    return (ex or hits)[0] if hits else None

tab = collections.defaultdict(lambda: collections.Counter())
percap = collections.defaultdict(collections.Counter)
val, newov = [], []
for nid, (truth, why, rm_other) in sorted(T.items()):
    r = rows[nid]
    eff = set(r["capability_ids"])
    src = "validated" if r["capability_link"] == "validated" else "heuristic"
    have = eff & set(P)
    for c in have:
        k = "correct" if c in truth else "wrong"
        tab[src][k] += 1; tab["all"][k] += 1; percap[c][k] += 1
    for c in truth - have:
        tab[src]["missing"] += 1; tab["all"]["missing"] += 1; percap[c]["missing"] += 1
    if not truth and not have:
        continue
    new = sorted((eff - (have - truth) - set(rm_other)) | truth, key=lambda c: (c not in truth, c))
    changed = set(new) != eff
    verdict = "corrected-M5" if changed else "confirmed-M5"
    rec = {"id": r["id"], "nodeid": nid, "validated_ids": new, "primary_id": None,
           "previous_ids": r["capability_ids"], "previous_link": r["capability_link"],
           "m5_truth": sorted(truth), "verdict": verdict,
           "reason": "M5 link validation: " + why}
    prev_prim = tests[nid].get("primary_capability")
    rec["primary_id"] = prev_prim if prev_prim in new else sorted(truth)[0]
    val.append(rec)
    if changed:
        # override against the inventory heuristic; merges the existing override for this id
        inv = set(tests[nid]["capability_ids"])
        o = override_for(nid)
        add = sorted((set(new) - inv) | ({c for c in (o["add"] if o else []) if c in new}))
        rem = sorted((inv - set(new)) | ({c for c in (o["remove"] if o else []) if c not in new}))
        reason = "M5 link validation: " + why
        if o:
            reason += f"; SUPERSEDES existing override (match={o['match']!r}), merged: its add/remove are kept"
        newov.append({"match": nid, "primary": rec["primary_id"], "add": add, "remove": rem,
                      "reason": reason})
def pr(c):
    p = c["correct"] / max(1, c["correct"] + c["wrong"]); rr = c["correct"] / max(1, c["correct"] + c["missing"])
    return f"{c['correct'] + c['wrong']} | {c['correct']} | {c['wrong']} | {c['missing']} | {p:.2f} | {rr:.2f}"
print("sample:", len(T), "tests;", sum(1 for v in T.values() if v[0]), "with an M5 PDE capability")
for k in ("heuristic", "validated", "all"):
    print("|", k, "|", pr(tab[k]), "|")
for c in P:
    if percap[c]:
        print("|", c, "|", percap[c]["correct"], "|", percap[c]["wrong"], "|", percap[c]["missing"], "|")
print("validation records:", len(val), "corrected:", sum(v["verdict"] == "corrected-M5" for v in val), "overrides:", len(newov))
if len(sys.argv) > 2:
    with open(sys.argv[2], "w") as f:
        for v in val: f.write(json.dumps(v) + "\n")
    with open(sys.argv[3], "w") as f:
        for o in newov: f.write(json.dumps(o) + "\n")
