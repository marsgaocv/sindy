"""M6.5c probe: true/false positives of ConstrainedSR3's `failed` state (re-review n-11, n-12).

Sweeps the R3 design (tests/sindy/test_m6d_numerics.py::_r3) over Θ scale a (1e-8..1e6), y
scale b, ν (1e-12..1e6), normalize_columns, and a set of constraint systems:

  well-posed      no nearly dependent rows (plain, rows scaled 1e8 vs 1, homogeneous 1e10 row)
  consistent      third row = row 0 + ε·g with d₃ = d₀ (ε = 1e-13, 1e-9): coefficients ≈ 2
  near-inconsist. same rows with d₃ = d₀ + δ·b/a (δ = 1e-6, 1e-2, 1): the constraints force
                  ‖Ξ‖ ≈ δ/(ε‖g‖)·b/a along an almost null direction of C
  below gate      ε = 1e-7 (cond(C) ≈ 1e7 < 1/√eps, no warning), δ = 1e-2, 1
  y = 0           n-11: y ≡ 0, consistent (d = [0, 2, 0]) and near-inconsistent (d₃ = 1)
  truth-consistent third row = row 0 + ε·g with d₃ = (row 0 + ε·g)·vec(Ξ_true): exactly
                  consistent with the generating coefficients (ε = 1e-13, 1e-9); negative
  pin             rank-deficient Θ (column 5 = column 4): a well-conditioned pin
                  ξ₄₀ - ξ₅₀ = P (P = 1e3, 1e10, along the null space of Θ) and the same pin with
                  a consistent near-copy row; legitimate by construction, labelled negative

Ground truth (computed from the design, independently of the solver): the constraint-forced
blow-up B = ‖C⁺d‖ / ‖Ξ_true‖ with C⁺d the minimum-norm solution of the constraints alone
(np.linalg.lstsq, float64), Ξ_true the generating coefficients (scaled by b/a; for y = 0 the
scale of the well-conditioned rows, 2). A case is POSITIVE (should not be reported as
converged) when cond(C) > 1/√eps and B ≥ 10, NEGATIVE when B ≤ 2, GREY otherwise; positives
with cond(C) ≤ 1/√eps are listed as `below_gate` (out of scope of the check, see the report).

Usage: python constraint_check_grid.py OUT.json   (PYTHONPATH must point at src/ to test)
"""
import itertools
import json
import sys
import warnings
from collections import Counter

import numpy as np

from sindy.optimizers import ConstrainedSR3

GATE = 1.0 / np.sqrt(np.finfo(np.float64).eps)


def base():
    rng = np.random.default_rng(0)
    n, p, d = 200, 6, 2
    th = rng.normal(size=(n, p))
    xi = np.zeros((p, d))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    y = th @ xi + 1e-3 * rng.normal(size=(n, d))
    c = np.zeros((2, p * d))
    c[0, 0], c[0, 2], c[1, 3] = 1, 1, 1
    g = rng.normal(size=p * d)
    return th, y, xi, c, g


def systems(c, g, xi):
    """(name, C, d at unit scale, family). d is multiplied by b/a by the caller."""
    out = [("wellposed", c, np.array([0.0, 2.0]), "wellposed"),
           ("rowscaled", np.diag([1e8, 1.0]) @ c, np.array([0.0, 2.0]), "wellposed"),
           ("homogeneous", 1e10 * c[:1], np.zeros(1), "wellposed")]
    for eps in (1e-13, 1e-9):
        c3 = np.vstack([c, c[0] + eps * g])
        out.append((f"consistent_eps{eps:g}", c3, np.array([0.0, 2.0, 0.0]), "consistent"))
        for delta in (1e-6, 1e-2, 1.0):
            out.append((f"nearinc_eps{eps:g}_d{delta:g}", c3, np.array([0.0, 2.0, delta]),
                        "near_inconsistent"))
        out.append((f"truthcons_eps{eps:g}", c3, c3 @ xi.ravel(), "truth_consistent"))
    c3 = np.vstack([c, c[0] + 1e-7 * g])
    for delta in (1e-2, 1.0):
        out.append((f"belowgate_eps1e-07_d{delta:g}", c3, np.array([0.0, 2.0, delta]),
                    "below_gate"))
    return out


def pins(g):
    """Rank-deficient Θ (column 5 = column 4) with null-space pins (label negative)."""
    pin = np.zeros((1, 12))
    pin[0, 8], pin[0, 10] = 1, -1                 # ξ[4,0] - ξ[5,0]
    near = np.vstack([pin, pin[0] + 1e-13 * g])
    out = []
    for size in (1e3, 1e10):
        out.append((f"pin{size:g}", pin, np.array([size]), "pin"))
        out.append((f"pin{size:g}_nearcopy", near, np.array([size, size + 1e-13 * g @
                                                            _pin_xi(size).ravel()]), "pin"))
    return out


def _pin_xi(size):
    xi = np.zeros((6, 2))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    xi[4, 0], xi[5, 0] = size / 2, -size / 2
    return xi


def label(cm, d, scale_true):
    rn = np.linalg.norm(cm, axis=1)
    cn = cm / rn[:, None]
    s = np.linalg.svd(cn, compute_uv=False)
    cond = float(s[0] / s[-1])
    forced = np.linalg.lstsq(cm, d, rcond=None)[0]
    b = float(np.linalg.norm(forced) / scale_true)
    if b >= 10:
        lab = "positive" if cond > GATE else "below_gate"
    elif b <= 2:
        lab = "negative"
    else:
        lab = "grey"
    return lab, cond, b


class _Raised:
    """Stand-in result for a fit that raised (state 'raised:<Exception>')."""
    def __init__(self, e):
        self.coef = np.full((6, 2), np.nan)
        self.status = type("S", (), {"state": f"raised:{type(e).__name__}",
                                     "message": str(e)})()


def fit(cm, d, th, y, nu, nc, lam):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ConstrainedSR3(constraint_lhs=cm, constraint_rhs=d, nu=nu, lam=lam,
                                  normalize_columns=nc).fit(th, y)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError) as e:
            return _Raised(e)


def main(out):
    th, y, xi, c, g = base()
    rows = []
    for a, b, nu, nc in itertools.product((1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6),
                                          (1e-6, 1.0, 1e6), (1e-12, 1e-6, 1.0, 1e6),
                                          (False, True)):
        th_def = th.copy()
        th_def[:, 5] = th_def[:, 4]
        for name, cm, d0, fam in systems(c, g, xi) + pins(g):
            if fam == "pin":                    # Θ rank-deficient, data from the base Ξ
                d = d0 * b / a
                lab, cond, blow = "negative", label(cm, d, 1.0)[1], float("nan")
                r = fit(cm, d, th_def * a, (th_def @ xi + (y - th @ xi)) * b, nu, nc,
                        1e-4 * b ** 2)
                rows.append(dict(a=a, b=b, nu=nu, normalize=nc, system=name, family=fam,
                                 label=lab, cond=cond, blowup=blow, state=r.status.state,
                                 max_abs_coef=float(np.nanmax(np.abs(r.coef)) if np.isfinite(r.coef).any() else np.nan) / (b / a),
                                 message=r.status.message))
                continue
            d = d0 * b / a
            lab, cond, blow = label(cm, d, np.linalg.norm(xi) * b / a)
            r = fit(cm, d, th * a, y * b, nu, nc, 1e-4 * b ** 2)
            rows.append(dict(a=a, b=b, nu=nu, normalize=nc, system=name, family=fam,
                             label=lab, cond=cond, blowup=blow, state=r.status.state,
                             max_abs_coef=float(np.nanmax(np.abs(r.coef)) if np.isfinite(r.coef).any() else np.nan) / (b / a),
                             message=r.status.message))
    for name, cm, d0, fam in systems(c, g, xi):   # n-11: y ≡ 0 (scale of the rows: 2)
        if fam == "wellposed" and name != "wellposed":
            continue
        for nu, nc in itertools.product((1e-12, 1.0, 1e6), (False, True)):
            lab, cond, blow = label(cm, d0, 2.0)
            r = fit(cm, d0, th, np.zeros_like(y), nu, nc, 1e-4)
            rows.append(dict(a=1.0, b=0.0, nu=nu, normalize=nc, system="y0_" + name,
                             family="y0_" + fam, label=lab, cond=cond, blowup=blow,
                             state=r.status.state, max_abs_coef=float(np.nanmax(np.abs(r.coef)) if np.isfinite(r.coef).any() else np.nan),
                             message=r.status.message))
    tally = Counter()
    for r in rows:
        bad = r["state"] == "failed"        # raised fits are counted apart
        if r["state"].startswith("raised"):
            tally[(r["label"], "raised")] += 1
            continue
        tally[(r["label"], "flagged" if bad else "not_flagged")] += 1
    summary = {"TP": tally[("positive", "flagged")], "FN": tally[("positive", "not_flagged")],
               "FP": tally[("negative", "flagged")], "TN": tally[("negative", "not_flagged")],
               "grey": {k[1]: v for k, v in tally.items() if k[0] == "grey"},
               "below_gate": {k[1]: v for k, v in tally.items() if k[0] == "below_gate"},
               "raised": {k[0]: v for k, v in tally.items() if k[1] == "raised"},
               "n": len(rows)}
    by_family = Counter((r["family"], r["label"], r["state"]) for r in rows)
    summary["by_family"] = {"/".join(k): v for k, v in sorted(by_family.items())}
    fn = [r for r in rows if r["label"] == "positive" and r["state"] != "failed"]
    summary["raised_cases"] = [{k: r[k] for k in ("a", "b", "nu", "normalize", "system",
                                                   "message")}
                               for r in rows if r["state"].startswith("raised")]
    summary["fn_max_abs_coef_range"] = ([min(r["max_abs_coef"] for r in fn),
                                         max(r["max_abs_coef"] for r in fn)] if fn else None)
    summary["inf_messages"] = sum("infx" in r["message"].replace(" ", "")
                                  or "inf x" in r["message"] for r in rows)
    for r in rows:
        r["message"] = r["message"][-400:] if r["state"] not in ("converged", "max_iter") else ""
    json.dump({"summary": summary, "rows": rows}, open(out, "w"))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
