"""Q-08 study adapter (M4 S2): STLSQ threshold units under column normalization.

One case = one dataset (system, seed, noise, sample size, feature scaling). On that identical
data the adapter fits every arm x ridge-alpha x threshold variant of the frozen protocol
(experiments/m4-q08-v1.yaml, preregistration research/m4/Q08_PROTOCOL.md):

  arms   none            STLSQ(normalize_columns=False)                       physical units
         norm_normalized STLSQ(normalize_columns=True, threshold_units="normalized")  upstream
         norm_physical   STLSQ(normalize_columns=True, threshold_units="physical")
  alpha  each value of q08.alphas (ridge; acts on normalized coefficients when normalized)
  tau    the frozen default threshold, and K candidate thresholds from the arm-symmetric
         "first-iterate path" rule: the geometric midpoints of the sorted magnitudes of the
         arm's own unthresholded ridge coefficients (threshold=0, unbias=False) in that arm's
         threshold units, plus one value below the smallest magnitude (K = P*D for all arms).

Selection uses the validation trajectory only: validation loss = mean over samples and channels
of (Theta_valid @ Xi - FD(x_valid))^2 / var(FD(x_valid)), computed on q08.validation_blocks
contiguous blocks; one-standard-error rule (fewest active terms among candidates within one SE
of the best mean, SE from the best candidate's block losses), then the larger threshold. The test inputs are only
used for prediction on the headline variants (default and selected per arm x alpha); scoring,
truth and the feature-scaling transform stay in the evaluator (sindy_bench.evaluate.score_q08).

The library and derivatives are computed once with the package (sindy.Polynomial,
sindy.FiniteDifference) and the optimizer is called directly; each headline variant is
re-fitted through sindy.SINDy and must reproduce the direct coefficients (pipeline check).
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
from harness.worker_io import main  # noqa: E402

import sindy  # noqa: E402

ARMS = {
    "none": dict(normalize_columns=False, threshold_units="normalized"),
    "norm_normalized": dict(normalize_columns=True, threshold_units="normalized"),
    "norm_physical": dict(normalize_columns=True, threshold_units="physical"),
}


def _val_blocks(pred, ref, n_blocks):
    """Validation loss per contiguous block: mean over samples and channels of the squared
    error normalized by the channel variance of ref (FD derivative of the observed validation
    trajectory; no truth involved). Non-finite predictions give +inf."""
    if not np.all(np.isfinite(pred)):
        return np.full(n_blocks, np.inf)
    e = (((pred - ref) ** 2) / np.maximum(ref.var(axis=0), 1e-300)).mean(axis=1)
    return np.array([b.mean() for b in np.array_split(e, n_blocks)])


def candidate_thresholds(raw):
    """First-iterate path rule: geometric midpoints of the sorted |raw| plus one value below
    the smallest; exactly raw.size candidates (ties give repeated values, still counted)."""
    a = np.sort(np.abs(raw).ravel())
    a = np.where(a > 0, a, np.min(a[a > 0]) if np.any(a > 0) else 1e-300)
    mids = np.sqrt(a[:-1] * a[1:])
    return np.concatenate([[a[0] / 2.0], mids])


def _select(blocks, nact, taus):
    """One-standard-error rule on the validation blocks: among candidates whose mean block loss
    is <= best mean + SE(best) (SE = sample std of the best's block losses / sqrt(n_blocks)),
    the fewest active terms, then the larger threshold, then the lower index. None if every
    candidate failed."""
    blocks = np.asarray(blocks, dtype=float)
    mean = blocks.mean(axis=1)
    ok = np.isfinite(mean)
    if not ok.any():
        return None
    b = int(np.argmin(np.where(ok, mean, np.inf)))
    se = blocks[b].std(ddof=1) / np.sqrt(blocks.shape[1])
    elig = [k for k in range(len(mean)) if ok[k] and mean[k] <= mean[b] + se]
    return min(elig, key=lambda k: (nact[k], -taus[k], k))


def run_case(inp):
    spec = inp["spec"]
    m = spec["method"]
    q = m["q08"]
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
    o = m["optimizer"]
    tau_def = float(o["threshold"])
    max_iter = int(o.get("max_iter", 20))
    n_blocks = int(q["validation_blocks"])
    t0 = time.perf_counter()

    variants, coefs, vals, vblocks, nacts, states = [], [], [], [], [], []
    raws, raw_meta, headline = [], [], []

    def one(arm, alpha, tau, setting, k=None):
        opt = sindy.STLSQ(threshold=tau, alpha=alpha, max_iter=max_iter, **ARMS[arm])
        try:
            r = opt.fit(theta, ydot)
            c, st = np.asarray(r.coef, dtype=np.float64), r.status.state
        except Exception as exc:             # recorded, never hidden; such a variant can't win
            c, st = np.full((P, D), np.nan), f"error: {type(exc).__name__}: {exc}"
        vb = _val_blocks(theta_v @ c, yv, n_blocks) if np.all(np.isfinite(c)) else \
            np.full(n_blocks, np.inf)
        val = float(vb.mean())
        variants.append({"arm": arm, "alpha": alpha, "tau": tau, "setting": setting, "k": k,
                         "state": st})
        coefs.append(c)
        vals.append(val)
        vblocks.append(vb)
        nacts.append(int(np.sum(np.abs(c) > 0)) if np.all(np.isfinite(c)) else P * D)
        states.append(st)
        return len(variants) - 1

    for arm in q["arms"]:
        for alpha in q["alphas"]:
            alpha = float(alpha)
            # unthresholded ridge coefficients in this arm's threshold units (first iterate)
            r0 = sindy.STLSQ(threshold=0.0, alpha=alpha, max_iter=max_iter, unbias=False,
                             **ARMS[arm]).fit(theta, ydot)
            raw = np.asarray(r0.coef, dtype=np.float64)
            if arm == "norm_normalized":
                raw = raw * norms[:, None]
            raws.append(raw)
            raw_meta.append({"arm": arm, "alpha": alpha, "tau_default": tau_def})
            i_def = one(arm, alpha, tau_def, "default")
            taus = candidate_thresholds(raw)
            ids = [one(arm, alpha, float(tk), "candidate", k) for k, tk in enumerate(taus)]
            sel = _select([vblocks[i] for i in ids], [nacts[i] for i in ids], list(taus))
            i_sel = ids[sel] if sel is not None else None
            if i_sel is not None:
                variants[i_sel]["selected"] = True
            headline.append((arm, alpha, "default", i_def))
            headline.append((arm, alpha, "selected", i_sel))
    fit_s = time.perf_counter() - t0

    # headline variants: refit through sindy.SINDy (pipeline check), test-input predictions
    stride = max(1, int(np.ceil(query["x_query"].shape[1] / int(q["eval_points"]))))
    xq = query["x_query"][:, ::stride]
    tf = query["t_forecast"][::stride]
    sim = dict(q["rollout"])
    dpred, fcs, hl_idx, hl_meta, pipe = [], [], [], [], []
    roll_fail, t1 = 0, time.perf_counter()
    for arm, alpha, setting, vi in headline:
        if vi is None:          # selection failed: an all-NaN placeholder scored as failure
            vi = one(arm, alpha, float("nan"), f"{setting}_missing")
        hl_idx.append(vi)
        hl_meta.append({"arm": arm, "alpha": alpha, "setting": setting, "variant": vi})
        c = coefs[vi]
        if not np.all(np.isfinite(c)):
            dpred.append(np.full(xq.shape, np.nan))
            fcs.append(np.full((query["x0"].shape[0], len(tf), D), np.nan))
            pipe.append(None)
            continue
        v = variants[vi]
        model = sindy.SINDy(lib, sindy.STLSQ(threshold=v["tau"], alpha=alpha, max_iter=max_iter,
                                             **ARMS[arm]), fd)
        model.fit(xtr, dt=dt)
        mc = np.asarray(model.coefficients())
        pipe.append(float(np.max(np.abs(mc - c))))
        dpred.append(np.stack([model.predict_derivative(x) for x in xq]))
        if sim.get("enabled", True):
            fc = []
            for x0 in query["x0"]:
                f = model._rollout(x0, t=tf, include_initial=True, method=sim["method"],
                                   rtol=sim["rtol"], atol=sim["atol"],
                                   max_steps=int(sim["max_steps"]))
                roll_fail += int(not f.status.ok)
                fc.append(f.states)
            fcs.append(np.stack(fc))
    head_s = time.perf_counter() - t1
    # the standard scorer sees the upstream configuration (M3 preset stlsq_norm): arm
    # norm_normalized, default threshold, alpha = optimizer.alpha
    a_m3 = float(o.get("alpha", 0.05))
    i_m3 = next(i for arm, al, s, i in headline
                if arm == "norm_normalized" and al == a_m3 and s == "default")
    out = {"coef": coefs[i_m3],
           "terms_json": np.array(json.dumps([[int(e) for e in tm] for tm in lib.terms(D)])),
           "q08_coefs": np.stack(coefs), "q08_variants_json": np.array(json.dumps(variants)),
           "q08_headline": np.array(hl_idx), "q08_headline_json": np.array(json.dumps(hl_meta)),
           "q08_deriv_pred": np.stack(dpred), "q08_stride": np.array(stride),
           "q08_raw": np.stack(raws), "q08_raw_json": np.array(json.dumps(raw_meta)),
           "q08_col_norms": norms, "q08_tau_default": np.array(tau_def),
           "q08_val_loss": np.array(vals), "q08_val_blocks": np.stack(vblocks)}
    if fcs:
        out["q08_forecast"] = np.stack(fcs)
    np.savez(spec["output_path"], **out)
    extra = {"n_variants": len(variants), "n_samples": int(theta.shape[0]), "P": P, "D": D,
             "stride": stride, "rollout_failures": roll_fail,
             "pipeline_check_maxabs": pipe, "headline": hl_meta,
             "variants": {"arm": [v["arm"] for v in variants],
                          "alpha": [v["alpha"] for v in variants],
                          "setting": [v["setting"] for v in variants],
                          "k": [v["k"] for v in variants],
                          "tau": [v["tau"] for v in variants],
                          "val_loss": [float(f"{x:.6g}") for x in vals],
                          "selected": [bool(v.get("selected")) for v in variants],
                          "state": [v["state"] for v in variants]}}
    return {"metrics": {}, "timings": {"fit_all_s": fit_s, "headline_s": head_s},
            "extra": extra, "artifacts": {"output": spec["output_path"]}}


if __name__ == "__main__":
    main(run_case, modules=["sindy", "numpy", "scipy"])
