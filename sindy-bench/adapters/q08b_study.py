"""Q-08b study adapter (M5): ridge penalty in normalized vs original coordinates under column
normalization (preregistration research/m5/Q08B_PROTOCOL.md, protocol experiments/m5-q08b-*).

One case = one dataset. Fixed for every fit: normalized design X = Θ D⁻¹ (D = column L2 norms
of the training library), threshold_units="normalized" (|z_j| ≥ τ), FD2 derivatives, the same
train/validation/test splits, STLSQ (max_iter 20, unbias=True, the package solver path).

  A0   α = 0 (shared negative control: R1 and R2 coincide)       sindy.STLSQ
  R1   penalty α‖z‖²,      α = λ                                 sindy.STLSQ (current behaviour)
  R2   penalty α‖D⁻¹z‖²,   α = λ·g,  g = geomean_j ‖θ_j‖₂²        sindy_bench.q08b_ridge
       (= ridge α‖c‖² on the original coefficients)

The anchor g makes the geometric mean over columns of R2's effective per-coefficient penalty on
the normalized design, α/‖θ_j‖₂², equal to λ, as in R1; both arms search the same λ grid.
For every (arm, λ) the threshold candidates are the arm's own first-iterate path (geometric
midpoints of the sorted |z| of the unthresholded ridge fit, plus one value below the smallest;
K = P·D), exactly the M4 rule. R1 and R2 each select (λ, τ) jointly from their pool of
len(λ)·K candidates, A0 selects τ from its K candidates, all by the one-standard-error rule on
validation blocks (fewest active terms, then the larger λ, then the larger τ, then the lower
index). The test split is used only for headline predictions; scoring is in the evaluator.

Identity checks recorded per case (protocol §5): every R2 variant against an independent STLSQ
in original coordinates with per-column thresholds τ/‖θ_j‖₂ (`orig_coords_reference`); the
helper with the R1 penalty against sindy.STLSQ (bitwise) at each per-λ R1 selection; the
helper with R2 at α = 0 against A0 (bitwise). Headline variants are refitted through
sindy.SINDy (pipeline check).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sindy-bench"))
from harness.worker_io import main  # noqa: E402

import sindy  # noqa: E402
from sindy_bench.q08b_ridge import RidgeUnitsSTLSQ, compare_to_reference  # noqa: E402


def _val_blocks(pred, ref, n_blocks):
    """As the M4 adapter: per contiguous block, mean over samples and channels of the squared
    error / channel variance of the FD derivative of the observed validation trajectory."""
    if not np.all(np.isfinite(pred)):
        return np.full(n_blocks, np.inf)
    e = (((pred - ref) ** 2) / np.maximum(ref.var(axis=0), 1e-300)).mean(axis=1)
    return np.array([b.mean() for b in np.array_split(e, n_blocks)])


def candidate_thresholds(raw):
    """M4 first-iterate path rule (raw in normalized threshold units)."""
    a = np.sort(np.abs(raw).ravel())
    a = np.where(a > 0, a, np.min(a[a > 0]) if np.any(a > 0) else 1e-300)
    return np.concatenate([[a[0] / 2.0], np.sqrt(a[:-1] * a[1:])])


def select(blocks, nact, lams, taus):
    """One-SE rule: eligible = mean <= best mean + SE(best); then fewest active terms, larger
    λ, larger τ, lower index. None if every candidate failed."""
    blocks = np.asarray(blocks, dtype=float)
    mean = blocks.mean(axis=1)
    ok = np.isfinite(mean)
    if not ok.any():
        return None
    b = int(np.argmin(np.where(ok, mean, np.inf)))
    se = blocks[b].std(ddof=1) / np.sqrt(blocks.shape[1])
    elig = [k for k in range(len(mean)) if ok[k] and mean[k] <= mean[b] + se]
    return min(elig, key=lambda k: (nact[k], -lams[k], -taus[k], k))


def make_opt(arm, alpha, tau, max_iter, unbias=True):
    if arm == "R2":
        return RidgeUnitsSTLSQ(threshold=tau, alpha=alpha, max_iter=max_iter,
                               penalty="original", unbias=unbias)
    return sindy.STLSQ(threshold=tau, alpha=alpha, max_iter=max_iter, normalize_columns=True,
                       threshold_units="normalized", unbias=unbias)


def run_case(inp):
    spec = inp["spec"]
    m = spec["method"]
    q = m["q08b"]
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    t = fit["t"]
    dt = float(t[1] - t[0])
    xtr, xva = fit["x_train"][0].astype(np.float64), fit["x_valid"][0].astype(np.float64)
    L = m["library"]
    lib = sindy.Polynomial(L["degree"], include_bias=L.get("include_bias", True))
    fd = sindy.FiniteDifference(order=m["differentiation"].get("order", 2))
    ydot, xu = fd.apply(xtr, dt)
    theta = lib.transform(xu)
    yv, xuv = fd.apply(xva, dt)
    theta_v = lib.transform(xuv)
    P, D = theta.shape[1], ydot.shape[1]
    norms = np.linalg.norm(theta, axis=0)
    g = float(np.exp(np.mean(np.log(norms ** 2))))     # R2 anchor (training design only)
    o = m["optimizer"]
    tau_def, a_def = float(o["threshold"]), float(o.get("alpha", 0.05))
    max_iter = int(o.get("max_iter", 20))
    n_blocks = int(q["validation_blocks"])
    lams = [float(v) for v in q["lambdas"]]
    check_all = q.get("identity_check", "all") == "all"
    t0 = time.perf_counter()

    variants, coefs, vblocks, nacts = [], [], [], []
    raws, raw_meta = [], []
    ident = {"r2_vs_orig_n": 0, "r2_vs_orig_support_mismatch": 0,
             "r2_vs_orig_support_entries": 0, "r2_vs_orig_max_rel": 0.0,
             "r2_vs_orig_max_abs_norm": 0.0, "r2_vs_orig_mismatch_margins": [],
             "r1_helper_vs_pkg_n": 0, "r1_helper_vs_pkg_max_abs": 0.0,
             "a0_r2_vs_pkg_n": 0, "a0_r2_vs_pkg_max_abs": 0.0}

    def one(arm, lam, alpha, tau, setting, k=None):
        try:
            r = make_opt(arm, alpha, tau, max_iter).fit(theta, ydot)
            c, st = np.asarray(r.coef, dtype=np.float64), r.status.state
        except Exception as exc:             # recorded, never hidden; such a variant can't win
            c, st = np.full((P, D), np.nan), f"error: {type(exc).__name__}: {exc}"
        vb = _val_blocks(theta_v @ c, yv, n_blocks) if np.all(np.isfinite(c)) else \
            np.full(n_blocks, np.inf)
        variants.append({"arm": arm, "lam": lam, "alpha": alpha, "tau": tau,
                         "setting": setting, "k": k, "state": st})
        coefs.append(c)
        vblocks.append(vb)
        nacts.append(int(np.sum(np.abs(c) > 0)) if np.all(np.isfinite(c)) else P * D)
        if arm == "R2" and check_all and alpha > 0:
            cr = compare_to_reference(theta, ydot, tau, alpha, max_iter)
            ident["r2_vs_orig_n"] += 1
            if not cr["support_equal"]:
                ident["r2_vs_orig_support_mismatch"] += 1
                ident["r2_vs_orig_support_entries"] += cr["support_diff"]
                ident["r2_vs_orig_mismatch_margins"].append(cr["margin"])
            else:
                ident["r2_vs_orig_max_rel"] = max(ident["r2_vs_orig_max_rel"], cr["coef_rel"])
                ident["r2_vs_orig_max_abs_norm"] = max(ident["r2_vs_orig_max_abs_norm"],
                                                       cr["coef_abs_norm"])
        return len(variants) - 1

    def pool(arm, lam, alpha):
        r0 = make_opt(arm, alpha, 0.0, max_iter, unbias=False).fit(theta, ydot)
        raw = np.asarray(r0.coef, dtype=np.float64) * norms[:, None]   # normalized units
        raws.append(raw)
        raw_meta.append({"arm": arm, "lam": lam, "alpha": alpha, "tau_default": tau_def})
        taus = candidate_thresholds(raw)
        return [one(arm, lam, alpha, float(tk), "candidate", k) for k, tk in enumerate(taus)]

    selected, per_lam = {}, {"R1": [], "R2": []}
    ids0 = pool("A0", 0.0, 0.0)
    s0 = select([vblocks[i] for i in ids0], [nacts[i] for i in ids0], [0.0] * len(ids0),
                [variants[i]["tau"] for i in ids0])
    selected["A0"] = ids0[s0] if s0 is not None else None
    for arm in ("R1", "R2"):
        ids = []
        for lam in lams:
            alpha = lam if arm == "R1" else lam * g
            li = pool(arm, lam, alpha)
            sl = select([vblocks[i] for i in li], [nacts[i] for i in li], [lam] * len(li),
                        [variants[i]["tau"] for i in li])
            per_lam[arm].append(li[sl] if sl is not None else None)
            ids += li
        sj = select([vblocks[i] for i in ids], [nacts[i] for i in ids],
                    [variants[i]["lam"] for i in ids], [variants[i]["tau"] for i in ids])
        selected[arm] = ids[sj] if sj is not None else None
    i_def = one("R1_default", None, a_def, tau_def, "default")
    for a, i in selected.items():
        if i is not None:
            variants[i]["selected"] = True
    fit_s = time.perf_counter() - t0

    # identity checks that need no extra variants: helper(R1 penalty) vs package, R2 at α = 0
    for i in per_lam["R1"]:
        if i is None:
            continue
        v = variants[i]
        h = RidgeUnitsSTLSQ(v["tau"], v["alpha"], max_iter, "normalized").fit(theta, ydot)
        ident["r1_helper_vs_pkg_n"] += 1
        ident["r1_helper_vs_pkg_max_abs"] = max(ident["r1_helper_vs_pkg_max_abs"],
                                               float(np.max(np.abs(h.coef - coefs[i]))))
    for i in [selected["A0"], ids0[0], ids0[-1]]:
        if i is None:
            continue
        h = RidgeUnitsSTLSQ(variants[i]["tau"], 0.0, max_iter, "original").fit(theta, ydot)
        ident["a0_r2_vs_pkg_n"] += 1
        ident["a0_r2_vs_pkg_max_abs"] = max(ident["a0_r2_vs_pkg_max_abs"],
                                           float(np.max(np.abs(h.coef - coefs[i]))))

    headline = [("A0", "selected", selected["A0"]), ("R1", "selected", selected["R1"]),
                ("R2", "selected", selected["R2"]), ("R1_default", "default", i_def)]
    stride = max(1, int(np.ceil(query["x_query"].shape[1] / int(q["eval_points"]))))
    xq = query["x_query"][:, ::stride]
    tf = query["t_forecast"][::stride]
    sim = dict(q["rollout"])
    dpred, fcs, hl_idx, hl_meta, pipe = [], [], [], [], []
    roll_fail, t1 = 0, time.perf_counter()
    for arm, setting, vi in headline:
        if vi is None:
            vi = one(arm, None, float("nan"), float("nan"), f"{setting}_missing")
        hl_idx.append(vi)
        v = variants[vi]
        hl_meta.append({"arm": arm, "setting": setting, "variant": vi, "lam": v["lam"],
                        "alpha": v["alpha"], "tau": v["tau"],
                        "val_loss": float(vblocks[vi].mean()), "n_active": nacts[vi]})
        c = coefs[vi]
        if not np.all(np.isfinite(c)):
            dpred.append(np.full(xq.shape, np.nan))
            fcs.append(np.full((query["x0"].shape[0], len(tf), D), np.nan))
            pipe.append(None)
            continue
        model = sindy.SINDy(lib, make_opt("R2" if arm == "R2" else "R1", v["alpha"], v["tau"],
                                          max_iter), fd)
        model.fit(xtr, dt=dt)
        mc = np.asarray(model.coefficients())
        pipe.append(float(np.max(np.abs(mc - c))))
        dpred.append(np.stack([model.predict_derivative(x) for x in xq]))
        fc = []
        for x0 in query["x0"]:
            f = model._rollout(x0, t=tf, include_initial=True, method=sim["method"],
                               rtol=sim["rtol"], atol=sim["atol"],
                               max_steps=int(sim["max_steps"]))
            roll_fail += int(not f.status.ok)
            fc.append(f.states)
        fcs.append(np.stack(fc))
    head_s = time.perf_counter() - t1

    def short(i):
        if i is None:
            return None
        v = variants[i]
        return {"variant": i, "lam": v["lam"], "tau": v["tau"], "n_active": nacts[i],
                "val_mean": float(f"{vblocks[i].mean():.6g}")}

    out = {"coef": coefs[i_def],
           "terms_json": np.array(json.dumps([[int(e) for e in tm] for tm in lib.terms(D)])),
           "q08_coefs": np.stack(coefs), "q08_variants_json": np.array(json.dumps(variants)),
           "q08_headline": np.array(hl_idx), "q08_headline_json": np.array(json.dumps(hl_meta)),
           "q08_deriv_pred": np.stack(dpred), "q08_stride": np.array(stride),
           "q08_raw": np.stack(raws), "q08_raw_json": np.array(json.dumps(raw_meta)),
           "q08_col_norms": norms, "q08_tau_default": np.array(tau_def),
           "q08_val_blocks": np.stack(vblocks), "q08_forecast": np.stack(fcs)}
    np.savez(spec["output_path"], **out)
    ident["r2_vs_orig_mismatch_margins"] = [float(f"{x:.3g}") for x in
                                            ident["r2_vs_orig_mismatch_margins"]]
    extra = {"n_variants": len(variants), "n_samples": int(theta.shape[0]), "P": P, "D": D,
             "anchor_g": g, "col_norm_min": float(norms.min()), "col_norm_max": float(norms.max()),
             "stride": stride, "rollout_failures": roll_fail, "pipeline_check_maxabs": pipe,
             "headline": hl_meta, "identity": ident,
             "per_lambda_selected": {a: [short(i) for i in per_lam[a]] for a in per_lam},
             "lambdas": lams,
             "variant_arm_counts": {a: sum(v["arm"] == a for v in variants)
                                    for a in ("A0", "R1", "R2", "R1_default")},
             "variant_errors": [i for i, v in enumerate(variants)
                                if str(v["state"]).startswith("error")]}
    return {"metrics": {}, "timings": {"fit_all_s": fit_s, "headline_s": head_s},
            "extra": extra, "artifacts": {"output": spec["output_path"]}}


if __name__ == "__main__":
    main(run_case, modules=["sindy", "numpy", "scipy"])
