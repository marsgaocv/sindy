"""M5c link validation for the M5c variant capabilities (REPLAY_RECONCILIATION_M5.md, stage
M5c, section 9).

The manual verdicts below were made by reading each v2.1.0 test body (lines cited). Run on the
outcomes.jsonl of a replay to measure the precision / recall of its effective links:

    python research/upstream/link_validation_m5c.py results/replay/20261227-182240/outcomes.jsonl
    # (+ two output paths: validation records, override lines; used once to write
    #  test_link_validation_m5c.jsonl and the M5c lines of test_link_overrides.jsonl)

The sample is every non-notebook test whose effective or inventory link names an M5c
capability, plus every test a source scan flags (ConstrainedSR3, EnsembleOptimizer,
ParameterizedLibrary, sparse_ind, weighted_*, reorder_constraints, coef_list).
"""
import collections
import json
import re
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2]) + "/"
RUN = sys.argv[1]            # outcomes.jsonl of the run whose effective links are validated
P = ['OPT-10', 'OPT-13', 'OPT-17', 'ENS-01', 'ENS-02', 'ENS-03', 'LIB-17', 'UTL-11']
O, F, PY, U = ("test/test_optimizers/test_optimizers.py::", "test/test_feature_library.py::",
               "test/test_pysindy.py::", "test/utils/test_utils.py::")
T = {}
def t(nid, caps, why, remove_other=(), add_other=()):
    T[nid] = (set(caps), why, list(remove_other), list(add_other))
CS = "ConstrainedSR3"
# --- ConstrainedSR3 (OPT-17: the class with equality constraints "plus SR3 arguments")
for r in ("L0", "l1"):
    t(O+f"test_constrained_sr3_prox_functions[{r}]", ["OPT-17"], f"ConstrainedSR3(regularizer={r!r}).fit on 1-D data, no constraints (L679-685); no cvxpy path (OPT-18) and no AxesArray (UTL-01): false positives", ["OPT-18", "UTL-01"])
    t(O+f"test_prox_functions[{r}-{CS}]", ["OPT-17"], f"ConstrainedSR3(regularizer={r!r}).fit (L655-662); equality path only: OPT-18 is a false positive; the prox functions are UTL-09 as for SR3", ["OPT-18"], ["UTL-09"])
for k in range(8):
    t(O+f"test_constrained_sr3_quadratic_library[params{k}]", ["OPT-17"] + (["OPT-13"] if k in (2, 3, 6, 7) else []), "ConstrainedSR3 in SINDy without and with identity equality constraints on a CustomLibrary (L443-492)" + ("; weighted regularizer with array reg_weight_lam (3, 9) (OPT-13)" if k in (2, 3, 6, 7) else ""))
for v in ("-1", "0", "3"):
    t(O+f"test_feature_format_constraints[{v}-{CS} max_iter]", ["OPT-17"], "ConstrainedSR3 equality constraints in 'feature' order force two coefficients (L817-850); no inequality path (OPT-18 false positive)", ["OPT-18"])
    t(O+f"test_target_format_constraints[{v}-{CS} max_iter]", ["OPT-17"], "ConstrainedSR3 equality constraints in 'target' order (constraint_order is part of OPT-17; upstream reorders internally) (L853-888); OPT-18 false positive", ["OPT-18"])
t(O+f"test_fit[{CS}]", ["OPT-17"], "WrappedOptimizer(ConstrainedSR3()).fit (L114-146): the wrapper path (OPT-27/OPT-29) around the class")
t(O+"test_fit_warn[optimizer2]", ["OPT-17"], "ConstrainedSR3(max_iter=1) with max_iter = 0 assigned after construction warns (L798-814); OPT-02 is the max_iter convention", [], ["OPT-02"])
t(O+f"test_general_bad_parameters[params0-{CS}]", ["OPT-17"], "ConstrainedSR3(reg_weight_lam=-1) raises ValueError (L221-227)")
t(O+f"test_general_bad_parameters[params1-{CS}]", ["OPT-17"], "ConstrainedSR3(max_iter=0) raises ValueError (L221-227)")
t(O+f"test_illegal_unbias[{CS}-opt_args1]", ["OPT-17"], "ConstrainedSR3(unbias=True, constraint_lhs=[1], constraint_rhs=[1]) raises (L688-705): equality constraints with unbias (OPT-06); no inequality path", ["OPT-18"], ["OPT-06"])
t(O+f"test_illegal_unbias[{CS}-opt_args2]", ["OPT-17"], "ConstrainedSR3(unbias=True, trimming_fraction=0.1) raises (L688-705): trimming (OPT-14) with unbias (OPT-06), as the SR3 parameter", ["OPT-18"], ["OPT-06", "OPT-14"])
t(O+f"test_initial_guess_sr3[{CS}]", ["OPT-17"], "ConstrainedSR3(max_iter=1, initial_guess) differs from the default start (L641-652); initial_guess is OPT-04", [], ["OPT-04"])
t(O+f"test_optimizers_verbose[{CS}]", ["OPT-17"], "ConstrainedSR3(verbose=True).fit (L1094-1113): verbose is OPT-11; no cvxpy path", ["OPT-18"], ["OPT-11"])
t(O+f"test_optimizers_verbose_cvxpy[{CS}]", ["OPT-17"], "ConstrainedSR3(verbose_cvxpy=True).fit without constraints (L1116-1130): verbose_cvxpy is listed under OPT-18 and OPT-11", [], ["OPT-11"])
t(O+f"test_sample_weight_optimizers[{CS}]", ["OPT-17"], "ConstrainedSR3().fit with sample_weight (L192-212): OPT-07; no inequality path", ["OPT-18"])
for k, why in ((6, "regularizer='l3' raises NotImplementedError"), (19, "initial_guess of the wrong shape raises ValueError at fit (OPT-04)"), (20, "constraint_order='None' with constraints raises ValueError")):
    t(O+f"test_specific_bad_parameters[{'NotImplementedError' if k == 6 else 'ValueError'}-{CS}-params{k}]", ["OPT-17"], f"ConstrainedSR3: {why} (L563-623); no inequality path", ["OPT-18"], ["OPT-04"] if k == 19 else [])
for k, why in ((8, "inequality_constraints=True with an l0 regularizer"), (9, "inequality_constraints=True without constraints")):
    t(O+f"test_specific_bad_parameters[ValueError-{CS}-params{k}]", [], f"ConstrainedSR3: {why} raises ValueError (L563-623): inequality-path validation only (OPT-18); the equality capability OPT-17 is not exercised", ["OPT-17"])
for k in (15, 16, 17):
    t(O+f"test_specific_bad_parameters[ValueError-{CS}-params{k}]", ["OPT-17", "OPT-13"], "ConstrainedSR3(regularizer='weighted_l*', reg_weight_lam=None) raises ValueError (L563-623): the weighted-regularizer check (OPT-13); OPT-18 false positive", ["OPT-18"])
t(O+f"test_specific_bad_parameters[ValueError-{CS}-params18]", ["OPT-17", "OPT-13"], "ConstrainedSR3(reg_weight_lam=-ones((5, 5))) raises ValueError (L563-623): array reg_weight_lam (OPT-13); OPT-18 false positive", ["OPT-18"])
for k in range(4):
    t(O+f"test_sr3_bad_parameters[params{k}-{CS}]", ["OPT-17"], "ConstrainedSR3 constructor ValueError (L230-242)" + ("; trimming_fraction out of range (OPT-14)" if k >= 2 else ""), [], ["OPT-14"] if k >= 2 else [])
for n, ln in (("test_sr3_trimming", "L748-767"), ("test_sr3_disable_trimming", "L770-781"), ("test_sr3_enable_trimming", "L784-795")):
    t(O+f"{n}[{CS}]", ["OPT-17"], f"ConstrainedSR3 trimming ({ln}): the trimming capability is OPT-14; no inequality path", ["OPT-18"], ["OPT-14"])
t(O+f"test_supports_multiple_targets[{CS}-True]", ["OPT-17"], "supports_multiple_targets(ConstrainedSR3()) (L90-106): UTL-12 on the default instance; OPT-18 false positive", ["OPT-18"])
for d in ("data_derivative_1d", "data_derivative_2d"):
    for r in ("weighted_l0", "weighted_l1"):
        t(O+f"test_weighted_prox_functions[{d}-{r}]", ["OPT-17", "OPT-13"], f"ConstrainedSR3(regularizer={r!r}, reg_weight_lam=ones((D, P))).fit (L665-676): weighted regularizer (OPT-13); no cvxpy path or AxesArray", ["OPT-18", "UTL-01"])
for k, (r, w) in enumerate((("l1", False), ("weighted_l1", True), ("l2", False), ("weighted_l2", True))):
    t(O+f"test_constrained_inequality_constraints[params{k}]", ["OPT-13"] if w else [], f"ConstrainedSR3(inequality_constraints=True, regularizer={r!r}) in SINDy (L891-928): the inequality path (OPT-18)" + ("; array reg_weight_lam (OPT-13)" if w else "; no M5c capability"))
for key, r, w in (("l1-lam0-20", "l1", False), ("weighted_l1-lam1-14.5", "weighted_l1", True), ("l2-lam2-76", "l2", False), ("weighted_l2-lam3-42.5", "weighted_l2", True)):
    t(O+f"test_constrained_sr3_penalty_term[{key}]", ["OPT-13"] if w else [], f"ConstrainedSR3._calculate_penalty({r!r}) on a cvxpy Variable (L495-508): cvxpy internals of the inequality path (OPT-18); the equality class OPT-17 and AxesArray UTL-01 are false positives" + ("; per-coefficient weights (OPT-13)" if w else ""), ["OPT-17", "UTL-01"])
# --- SR3 weighted (OPT-13)
for k in (10, 11, 12):
    t(O+f"test_specific_bad_parameters[ValueError-SR3-params{k}]", ["OPT-13"], "SR3(regularizer='weighted_l*', reg_weight_lam=None) raises ValueError (L563-623)")
t(O+"test_specific_bad_parameters[ValueError-SR3-params13]", ["OPT-13"], "SR3(reg_weight_lam=-ones((5, 5))) raises ValueError: array reg_weight_lam (L563-623)")
for k in (2, 3, 6, 7):
    t(O+f"test_sr3_quadratic_library[params{k}]", ["OPT-13"], "SR3(weighted_l1/l2, reg_weight_lam (3, 9)) in SINDy on a CustomLibrary (L407-440)")
t(O+"test_sindypi_bad_parameters[params5]", [], "SINDyPI(regularizer='weighted_l1') raises (L279-298): SINDyPI (IMP-02) parameter check; the SR3 weighted capability OPT-13 is not used", ["OPT-13"])
# --- STLSQ sparse_ind (OPT-10)
for n, ln in (("test_sparse_subset_multitarget", "L1141-1152"), ("test_sparse_subset_off_diagonal", "L1155-1163"), ("test_sparse_subset_unbias", "L1166-1174")):
    t(O+n, ["OPT-10"], f"STLSQ(sparse_ind=...) coef_ / optvar_non_sparse_ ({ln})")
t(O+"test_remove_and_decrement", ["OPT-10"], "the STLSQ sparse_ind index helper stlsq._remove_and_decrement (L1177-1184; OPT-10 as decided in review M1 m-1); it is a private symbol (UTL-05), so the replay bridges it as a placeholder", [], ["UTL-05"])
# --- EnsembleOptimizer (ENS-01 class + bagging, ENS-02 library ensemble, ENS-03 aggregator)
t(O+"test_ensemble_optimizer[optimizer_params0]", ["ENS-01", "ENS-02"], "EnsembleOptimizer(STLSQ(), library_ensemble=True, n_models=2).fit; coef_ shape and len(coef_list) (L1056-1069): library ensemble (ENS-02); the class and coef_list are ENS-01")
t(O+"test_ensemble_optimizer[optimizer_params1]", ["ENS-01"], "EnsembleOptimizer(bagging=True, n_models=2, n_subset=2) (L1056-1069)")
t(O+"test_ensemble_optimizer[optimizer_params2]", ["ENS-01", "ENS-02"], "EnsembleOptimizer(library_ensemble=True, bagging=True, n_models=2, n_subset=2) (L1056-1069)")
for k in range(3):
    t(O+f"test_bad_ensemble_params[params{k}]", ["ENS-01"], "EnsembleOptimizer constructor ValueError: no ensembling, n_models=0 or n_subset=0 (L1072-1083)")
t(O+"test_bad_ensemble_params[params3]", ["ENS-01", "ENS-02"], "EnsembleOptimizer(library_ensemble=True, n_candidates_to_drop=0) raises ValueError (L1072-1083): library-ensemble parameter (ENS-02)")
# --- pysindy / utils / feature library
t(PY+"test_linear_constraints", ["OPT-17"], "ConstrainedSR3 equality constraints in the default 'target' order through SINDy (L513-534)")
for d in ("data_1d", "data_lorenz"):
    t(PY+f"test_predict[optimizer2-{d}]", ["OPT-17"], "SINDy(optimizer=ConstrainedSR3()).fit / predict (L143-162)")
t(U+"test_reorder_constraints_1D", ["UTL-11"], "reorder_constraints on a 1-D string array, both directions (L12-26)")
t(U+"test_reorder_constraints_2D", ["UTL-11"], "reorder_constraints on a 2-D string array, both directions (L29-50)")
for k in range(4):
    t(F+f"test_parameterized_library_bad_parameters[params{k}]", ["LIB-17"], "ParameterizedLibrary constructor ValueError (L183-196)")
t(F+"test_parameterized_library", ["LIB-17"], "ParameterizedLibrary over PDELibrary / WeakPDELibrary fitted with u (L593-658)")

rows = {json.loads(l)["nodeid"]: json.loads(l) for l in open(RUN)}
tests = {json.loads(l)["nodeid"]: json.loads(l) for l in open(ROOT + "research/upstream/tests.jsonl")}
ovs = [json.loads(l) for l in open(ROOT + "research/upstream/test_link_overrides.jsonl")]
def override_for(nid):           # as inventory._override_for
    hits = [o for o in ovs if nid == o["match"] or ("[" not in o["match"] and nid.split("[")[0] == o["match"])
            or (o.get("match_regex") and re.fullmatch(o["match_regex"], nid))]
    ex = [o for o in hits if o["match"] == nid]
    return (ex or hits)[0] if hits else None

tab = collections.defaultdict(lambda: collections.Counter())
percap = collections.defaultdict(collections.Counter)
val, newov = [], []
for nid, (truth, why, rm_other, add_other) in sorted(T.items()):
    r = rows[nid]
    eff = set(r["capability_ids"])
    src = "validated" if r["capability_link"] == "validated" else "heuristic"
    have = eff & set(P)
    for c in have:
        k = "correct" if c in truth else "wrong"
        tab[src][k] += 1; tab["all"][k] += 1; percap[c][k] += 1
    for c in truth - have:
        tab[src]["missing"] += 1; tab["all"]["missing"] += 1; percap[c]["missing"] += 1
    new = sorted((eff - (have - truth) - set(rm_other)) | truth | set(add_other),
                 key=lambda c: (c not in truth, c))
    if not truth and not have and set(new) == eff:
        continue
    changed = set(new) != eff
    verdict = "corrected-M5c" if changed else "confirmed-M5c"
    rec = {"id": r["id"], "nodeid": nid, "validated_ids": new, "primary_id": None,
           "previous_ids": r["capability_ids"], "previous_link": r["capability_link"],
           "m5c_truth": sorted(truth), "verdict": verdict,
           "reason": "M5c link validation: " + why}
    prev_prim = tests[nid].get("primary_capability")
    rec["primary_id"] = prev_prim if prev_prim in new else (sorted(truth) or new)[0]
    val.append(rec)
    if changed:
        inv = set(tests[nid]["capability_ids"])
        o = override_for(nid)
        add = sorted((set(new) - inv) | ({c for c in (o["add"] if o else []) if c in new}))
        rem = sorted((inv - set(new)) | ({c for c in (o["remove"] if o else []) if c not in new}))
        reason = "M5c link validation: " + why
        if o:
            reason += f"; SUPERSEDES existing override (match={o['match']!r}), merged: its add/remove are kept"
        newov.append({"match": nid, "primary": rec["primary_id"], "add": add, "remove": rem,
                      "reason": reason})
def pr(c):
    p = c["correct"] / max(1, c["correct"] + c["wrong"]); rr = c["correct"] / max(1, c["correct"] + c["missing"])
    return f"{c['correct'] + c['wrong']} | {c['correct']} | {c['wrong']} | {c['missing']} | {p:.2f} | {rr:.2f}"
print("sample:", len(T), "tests;", sum(1 for v in T.values() if v[0]), "with an M5c capability")
for k in ("heuristic", "validated", "all"):
    print("|", k, "|", pr(tab[k]), "|")
for c in P:
    if percap[c]:
        print("|", c, "|", percap[c]["correct"], "|", percap[c]["wrong"], "|", percap[c]["missing"], "|")
print("validation records:", len(val), "corrected:", sum(v["verdict"] == "corrected-M5c" for v in val), "overrides:", len(newov))
if len(sys.argv) > 2:
    with open(sys.argv[2], "w") as f:
        for v in val: f.write(json.dumps(v) + "\n")
    with open(sys.argv[3], "w") as f:
        for o in newov: f.write(json.dumps(o) + "\n")
