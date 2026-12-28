"""M7-R5 probe: the ConstrainedSR3 `failed` state on structured adversarial designs
(acceptance criterion and labels: research/m6_5/constraint_check_v2.md, written before this ran).

    PYTHONPATH=<tree>/src python constraint_check_grid_v2.py OUT.json[.gz]

OUT.json keeps every field; OUT.json.gz is the compact committed form (rows as lists under
`columns`, no messages).

Families (§2.2): v1 (the 3,726 fits of constraint_check_grid.py, development data), N1
near-collinear library columns, N2 polynomial library on a narrow range, N3 columns scaled
1e-6..1e6, N4 redundant constraints, N5 large well-conditioned demands. Every system is fitted
at Θ scale a, y scale b, ν, normalize_columns and lam (108 settings; v1 keeps its own sweep).

Labels use NumPy/SciPy only (never `sindy`), in column-normalized units (ξ̃_p = ξ_p·‖θ_p‖):
  Δ      = ‖C̃⁺d̃ − C̃_s⁺d̃_s‖, C̃_s = the system without its designed nearly dependent rows
  T      = max(‖Ξ̃_true‖, ‖Ξ̃_LS‖, ‖C̃_s⁺d̃_s‖)
  damage = m_all − m_s   (min ‖Y − Θ̃ξ‖ under all constraints vs under C̃_s; Kronecker form,
                          scipy.linalg.null_space)
  positive   cond > 1/√eps and (Δ ≥ 10T or damage ≥ 2(‖Y‖ + m_s))
  negative   Δ ≤ 2T and damage ≤ 0.5(‖Y‖ + m_s)
  below_gate cond ≤ 1/√eps with the positive condition; grey otherwise.
"""
import gzip
import hashlib
import importlib.util
import itertools
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from sindy.optimizers import ConstrainedSR3

GATE = 1.0 / np.sqrt(np.finfo(np.float64).eps)
HERE = Path(__file__).resolve().parent
SETTINGS = list(itertools.product((1e-6, 1.0, 1e6), (1e-6, 1.0, 1e6), (1e-6, 1.0, 1e6),
                                  (False, True), (1e-4, 1.0)))     # a, b, nu, normalize, lam/b²


# ------------------------------------------------------------------ labels (no sindy)
def _rn(c, d):
    n = np.linalg.norm(c, axis=1)
    n = np.where(n > 0, n, 1.0)
    return c / n[:, None], d / n


def _min_misfit(th, y, c, d):
    """min ‖Y − Θξ‖ subject to C·vec(ξ) = d (vec row-major (P, D))."""
    n, p = th.shape
    dd = y.shape[1]
    a = np.kron(th, np.eye(dd))
    cr, dr = _rn(c, d)
    x0 = np.linalg.lstsq(cr, dr, rcond=None)[0]
    nb = null_space(cr)
    r = y.ravel() - a @ x0
    if nb.shape[1]:
        an = a @ nb
        r = r - an @ np.linalg.lstsq(an, r, rcond=None)[0]
    return float(np.linalg.norm(r))


def label(th, y, xi_true, c, d, weak_rows):
    cn = np.linalg.norm(th, axis=0)
    cn = np.where(cn > 0, cn, 1.0)
    dd = y.shape[1]
    tht = th / cn
    ct = c / np.repeat(cn, dd)[None, :]
    keep = np.ones(c.shape[0], bool)
    keep[list(weak_rows)] = False
    cr, dr = _rn(ct, d)
    s = np.linalg.svd(cr, compute_uv=False)
    s = s[s > np.finfo(float).eps * max(cr.shape) * s[0]]
    cond = float(s[0] / s[-1])
    full = np.linalg.lstsq(cr, dr, rcond=None)[0]
    if keep.any():
        crs, drs = cr[keep], dr[keep]
        strong = np.linalg.lstsq(crs, drs, rcond=None)[0]
    else:
        crs, drs, strong = np.zeros((0, cr.shape[1])), np.zeros(0), np.zeros(cr.shape[1])
    delta = float(np.linalg.norm(full - strong))
    ls = np.linalg.lstsq(tht, y, rcond=None)[0]
    t = max(float(np.linalg.norm(xi_true * cn[:, None])), float(np.linalg.norm(ls)),
            float(np.linalg.norm(strong)))
    m_all = _min_misfit(tht, y, ct, d)
    m_s = _min_misfit(tht, y, ct[keep], d[keep]) if keep.any() else \
        float(np.linalg.norm(y - tht @ ls))
    damage = m_all - m_s
    ynorm = float(np.linalg.norm(y))
    pos = delta >= 10 * t or damage >= 2 * (ynorm + m_s)
    if pos:
        lab = "positive" if cond > GATE else "below_gate"
    elif delta <= 2 * t and damage <= 0.5 * (ynorm + m_s):
        lab = "negative"
    else:
        lab = "grey"
    return lab, dict(cond=cond, delta=delta, T=t, damage=damage, y=ynorm, m_s=m_s)


# ------------------------------------------------------------------ fits
def _h(r):
    """sha256 prefix of the returned coefficients (A3: bitwise identity between trees)."""
    return hashlib.sha256(np.ascontiguousarray(r.coef).tobytes()).hexdigest()[:16]


class _Raised:
    def __init__(self, e):
        self.coef = np.full((1, 1), np.nan)
        self.status = type("S", (), {"state": f"raised:{type(e).__name__}",
                                     "message": str(e)})()


def fit(c, d, th, y, nu, nc, lam):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, nu=nu, lam=lam,
                                  normalize_columns=nc).fit(th, y)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError) as e:
            return _Raised(e)


# ------------------------------------------------------------------ designs
def r3(rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    n, p, dd = 200, 6, 2
    th = rng.normal(size=(n, p))
    xi = np.zeros((p, dd))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    noise = 1e-3 * rng.normal(size=(n, dd))
    c = np.zeros((2, p * dd))
    c[0, 0], c[0, 2], c[1, 3] = 1, 1, 1
    g = rng.normal(size=p * dd)
    return th, xi, noise, c, g


def e(idx, k=12):
    v = np.zeros(k)
    v[idx] = 1.0
    return v


def family_n1():
    """Near-collinear pair: column 5 = column 4 + cc·noise. Weak direction near the null space of
    Θ (e40 − e50, the reviewer's probe) or well represented (e00 − e20)."""
    th0, xi, noise, c, _ = r3()
    rng = np.random.default_rng(1)
    z = rng.normal(size=th0.shape[0])
    out = []
    for cc in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        th = th0.copy()
        th[:, 5] = th[:, 4] + cc * z
        for wname, w in (("null", e(8) - e(10)), ("range", e(0) - e(4))):
            for eps in (1e-10, 1e-12, 1e-13):
                cm = np.vstack([c, c[0] + eps * w])
                for delta in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1.0):
                    out.append((f"c{cc:g}_{wname}_eps{eps:g}_d{delta:g}", th, xi, noise, cm,
                                np.array([0.0, 2.0, delta]), [2]))
    return out


def family_n2():
    """Polynomial library x^0..x^4 of one state on x ∈ [1, 1 + w]."""
    out = []
    rng = np.random.default_rng(2)
    for w in (1e-1, 1e-2):
        x = np.linspace(1.0, 1.0 + w, 400)
        th = np.vander(x, 5, increasing=True)
        xi = np.array([[0.5], [-1.0], [0.3], [0.0], [0.0]])
        noise = 1e-3 * rng.normal(size=(400, 1)) * np.linalg.norm(th @ xi) / 20
        c = np.zeros((2, 5))
        c[0, 0], c[0, 1], c[1, 2] = 1, 1, 1           # ξ0 + ξ1 = −0.5, ξ2 = 0.3 (truth)
        g = rng.normal(size=5)
        for eps in (1e-10, 1e-13):
            cm = np.vstack([c, c[0] + eps * g])
            for delta in (0.0, 1e-6, 1e-2, 1.0):
                d3 = float((c[0] + eps * g) @ xi.ravel()) + delta
                out.append((f"w{w:g}_eps{eps:g}_d{delta:g}", th, xi, noise, cm,
                            np.array([-0.5, 0.3, d3]), [2]))
    return out


def family_n3():
    """R3 design with columns scaled by 10^k, k = (−6, −3, 0, 0, 3, 6); truth rescaled so each
    term contributes as before; constraints written in column-normalized units and converted to
    physical ones (C = C̃·diag(‖θ_p‖))."""
    th0, xi0, noise, c, g = r3()
    k = np.array([-6, -3, 0, 0, 3, 6], float)
    th = th0 * 10.0 ** k
    xi = xi0 / 10.0 ** k[:, None]
    cn = np.repeat(np.linalg.norm(th, axis=0), 2)
    xit = (xi * np.linalg.norm(th, axis=0)[:, None]).ravel()
    out = []
    for wname, w in (("small_vs_large", e(0) - e(10)), ("large_pair", e(8) - e(10))):
        for eps in (1e-10, 1e-13):
            ct = np.vstack([c, c[0] + eps * w])
            dt = ct @ xit
            for delta in (0.0, 1e-6, 1e-2, 1.0):
                d = dt + np.array([0.0, 0.0, delta * np.linalg.norm(xit)])
                out.append((f"{wname}_eps{eps:g}_d{delta:g}", th, xi, noise,
                            ct * cn[None, :], d, [2]))     # C̃·ξ̃ = d  ⇔  (C̃·diag‖θ‖)·ξ = d
    return out


def family_n4():
    """Redundant constraints: exact duplicate, exact sum, near sum."""
    th, xi, noise, c, g = r3()
    out = [("duplicate", th, xi, noise, np.vstack([c, c[0]]), np.array([0.0, 2.0, 0.0]), [2]),
           ("sum", th, xi, noise, np.vstack([c, c[0] + c[1]]), np.array([0.0, 2.0, 2.0]), [2])]
    for eps in (1e-10, 1e-13):
        for delta in (0.0, 1e-6, 1.0):
            out.append((f"nearsum_eps{eps:g}_d{delta:g}", th, xi, noise,
                        np.vstack([c, c[0] + c[1] + eps * g]),
                        np.array([0.0, 2.0, 2.0 + delta]), [2]))
    return out


def family_n5():
    """A well-conditioned row pinning ξ[3,0] at 2e3 (1e3 × the truth scale), alone, with a
    consistent near-copy, and with near-inconsistent copies."""
    th, xi, noise, c, g = r3()
    pin = e(6)
    xp = xi.copy()
    xp[3, 0] = 2e3
    cm = np.vstack([c, pin])
    out = [("pin2e3", th, xi, noise, cm, np.array([0.0, 2.0, 2e3]), [])]
    near = np.vstack([cm, pin + 1e-13 * g])
    d_cons = float(near[3] @ xp.ravel())
    for delta in (0.0, 1e-6, 1.0):
        out.append((f"pin2e3_nearcopy_d{delta:g}", th, xi, noise, near,
                    np.array([0.0, 2.0, 2e3, d_cons + delta]), [3]))
    return out


def v1_cases():
    spec = importlib.util.spec_from_file_location("v1", HERE / "constraint_check_grid.py")
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)
    return v1


def run_family(name, systems, rows):
    for sname, th, xi, noise, cm, d0, weak in systems:
        labels = {}
        for a, b, nu, nc, lam in SETTINGS:
            # physical scaling: Θ·a, Y·b, Ξ·b/a, d·b/a
            th_a, y_b, d = th * a, (th @ xi + noise) * b, d0 * b / a
            if (a, b) not in labels:
                labels[(a, b)] = label(th_a, y_b, xi * b / a, cm, d, weak)
            lab, info = labels[(a, b)]
            r = fit(cm, d, th_a, y_b, nu, nc, lam * b * b)
            rows.append(dict(family=name, system=sname, a=a, b=b, nu=nu, normalize=nc,
                             lam=lam, label=lab, state=r.status.state, coef_sha=_h(r),
                             message=r.status.message[-300:] if r.status.state != "converged"
                             and r.status.state != "max_iter" else "", **info))


def run_v1(rows):
    """The v1 grid with its v1 labels and the v2 labels."""
    v1 = v1_cases()
    th, y, xi, c, g = v1.base()
    noise = y - th @ xi
    weak_of = {"wellposed": [], "rowscaled": [], "homogeneous": []}
    for a, b, nu, nc in itertools.product((1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6),
                                          (1e-6, 1.0, 1e6), (1e-12, 1e-6, 1.0, 1e6),
                                          (False, True)):
        th_def = th.copy()
        th_def[:, 5] = th_def[:, 4]
        for name, cm, d0, fam in v1.systems(c, g, xi) + v1.pins(g):
            weak = weak_of.get(name, [cm.shape[0] - 1] if cm.shape[0] > 1 else [])
            d = d0 * b / a
            if fam == "pin":
                t_a, y_b = th_def * a, (th_def @ xi + noise) * b
                lab1 = "negative"
            else:
                t_a, y_b = th * a, y * b
                lab1 = v1.label(cm, d, np.linalg.norm(xi) * b / a)[0]
            lab2, info = label(t_a, y_b, xi * b / a, cm, d, weak)
            r = fit(cm, d, t_a, y_b, nu, nc, 1e-4 * b ** 2)
            rows.append(dict(family="v1_" + fam, system=name, a=a, b=b, nu=nu, normalize=nc,
                             lam=1e-4, label=lab2, label_v1=lab1, state=r.status.state,
                             coef_sha=_h(r), message="", **info))
    for name, cm, d0, fam in v1.systems(c, g, xi):
        if fam == "wellposed" and name != "wellposed":
            continue
        weak = [] if fam == "wellposed" else [cm.shape[0] - 1]
        for nu, nc in itertools.product((1e-12, 1.0, 1e6), (False, True)):
            lab1 = v1.label(cm, d0, 2.0)[0]
            lab2, info = label(th, np.zeros_like(y), np.zeros_like(xi), cm, d0, weak)
            r = fit(cm, d0, th, np.zeros_like(y), nu, nc, 1e-4)
            rows.append(dict(family="v1_y0_" + fam, system="y0_" + name, a=1.0, b=0.0, nu=nu,
                             normalize=nc, lam=1e-4, label=lab2, label_v1=lab1,
                             state=r.status.state, coef_sha=_h(r), message="", **info))


def tally(rows, key="label"):
    t = Counter()
    for r in rows:
        lab = r.get(key)
        if lab is None:
            continue
        if r["state"].startswith("raised"):
            t[(lab, "raised")] += 1
        else:
            t[(lab, "flagged" if r["state"] == "failed" else "not_flagged")] += 1
    return {"TP": t[("positive", "flagged")], "FN": t[("positive", "not_flagged")],
            "FP": t[("negative", "flagged")], "TN": t[("negative", "not_flagged")],
            "grey": {k[1]: v for k, v in t.items() if k[0] == "grey"},
            "below_gate": {k[1]: v for k, v in t.items() if k[0] == "below_gate"},
            "raised": {k[0]: v for k, v in t.items() if k[1] == "raised"}}


def main(out):
    rows = []
    run_v1(rows)
    for name, fam in (("N1", family_n1), ("N2", family_n2), ("N3", family_n3),
                      ("N4", family_n4), ("N5", family_n5)):
        run_family(name, fam(), rows)
    fams = sorted({r["family"] for r in rows})
    summary = {"n": len(rows), "v2_labels": tally(rows),
               "v1_grid_v1_labels": tally([r for r in rows if "label_v1" in r], "label_v1"),
               "by_family": {f: tally([r for r in rows if r["family"] == f]) for f in fams}}
    # A4: one decision per design case (family, system) across all settings, ignoring raises
    dec = defaultdict(set)
    for r in rows:
        if not r["state"].startswith("raised"):
            dec[(r["family"], r["system"])].add(r["state"] == "failed")
    summary["A4_mixed_decisions"] = sorted("/".join(k) for k, v in dec.items() if len(v) > 1)
    summary["errors"] = [{k: r[k] for k in ("family", "system", "a", "b", "nu", "normalize",
                                             "lam", "label", "state")}
                         for r in rows if (r["label"] == "positive" and r["state"] != "failed"
                                           and not r["state"].startswith("raised"))
                         or (r["label"] == "negative" and r["state"] == "failed")][:200]
    if out.endswith(".gz"):
        cols = ("family", "system", "a", "b", "nu", "normalize", "lam", "label", "label_v1",
                "state", "coef_sha", "cond", "delta", "T", "damage")
        with gzip.open(out, "wt") as f:
            json.dump({"summary": summary, "columns": cols,
                       "rows": [[r.get(k) for k in cols] for r in rows]}, f,
                      separators=(",", ":"))
    else:
        json.dump({"summary": summary, "rows": rows}, open(out, "w"))
    s = dict(summary)
    s["errors"] = len(summary["errors"])
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
