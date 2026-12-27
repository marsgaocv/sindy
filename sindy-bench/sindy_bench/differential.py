"""Differential testing: compare two implementations case-by-case in the canonical basis.

Never requires bitwise equality. Each paired case is classified automatically into
  agree                    supports equal and coefficients within atol + rtol*|c|
  coef_mismatch            supports equal, coefficients differ beyond tolerance
  near_threshold           supports differ only in terms whose magnitude (in either
                           implementation) lies within `margin` of the sparsity threshold
  support_mismatch         supports differ elsewhere
  missing                  one side has no result / failed
Automatic classes are *triage hints*. Any non-`agree` case gets a reproducer JSON under
tests/differential/cases/ with `triage: "unresolved"`, to be classified by a human/agent as
candidate_bug | reference_bug | convention_mismatch | numerical_ambiguity | unresolved
after checking against mathematics or an independent implementation (plan §6.4).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate import _canon
from .metrics import ACTIVE_TOL


def load_coef(output_npz: Path) -> dict[tuple, float]:
    o = np.load(output_npz, allow_pickle=False)
    terms = [_canon(t) for t in json.loads(str(o["terms_json"]))]
    coef = o["coef"]
    if len(set(terms)) != len(terms):
        dup = sorted({str(t) for t in terms if terms.count(t) > 1})
        raise ValueError(f"duplicate canonical terms in {output_npz}: {dup}")
    out = {}
    for i, t in enumerate(terms):
        for d in range(coef.shape[1]):
            out[(d, t)] = float(coef[i, d])
    return out


def input_fingerprint(artifacts: Path) -> str:
    """Hash of everything the fitter was given: spec data_hash + array contents of fit/query.npz.
    (npz bytes are not hashed directly: zip member timestamps differ between runs.)"""
    h = hashlib.sha256()
    spec = json.loads((artifacts / "spec.json").read_text())
    h.update(str(spec.get("data_hash")).encode())
    # Review R-5: the fitter's configuration is part of its input (method/solver settings, dtype,
    # task, system kind), not only the data.
    h.update(json.dumps({k: spec.get(k) for k in ("system", "kind", "dim", "method", "task", "dtype")},
                        sort_keys=True, default=str).encode())
    for name in ("fit.npz", "query.npz"):
        f = artifacts / name
        if not f.exists():
            h.update(f"<no {name}>".encode())
            continue
        z = np.load(f, allow_pickle=False)
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(f"{name}:{k}:{a.dtype.str}:{a.shape}".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def compare_coefs(a: dict, b: dict, threshold: float | None, rtol=1e-6, atol=1e-9,
                  margin=0.1) -> dict[str, Any]:
    keys = sorted(set(a) | set(b), key=str)
    nan_a = {k for k in keys if math.isnan(a.get(k, 0.0))}
    nan_b = {k for k in keys if math.isnan(b.get(k, 0.0))}
    if nan_a or nan_b:
        # Review R-4: NaN positions must coincide; the finite remainder is compared with the
        # ordinary tolerance/support rules (missing == explicit zero), never by exact equality.
        rest = compare_coefs({k: v for k, v in a.items() if k not in nan_a | nan_b},
                             {k: v for k, v in b.items() if k not in nan_a | nan_b},
                             threshold, rtol=rtol, atol=atol, margin=margin)
        rest["nan_terms_a"] = [str(k) for k in sorted(nan_a, key=str)]
        rest["nan_terms_b"] = [str(k) for k in sorted(nan_b, key=str)]
        rest["note"] = "non-finite coefficients"
        if nan_a != nan_b:
            rest["finite_class"] = rest["class"]
            rest["class"] = "nan_mismatch"
        return rest
    sa = {k for k in keys if abs(a.get(k, 0.0)) > ACTIVE_TOL}
    sb = {k for k in keys if abs(b.get(k, 0.0)) > ACTIVE_TOL}
    diff_support = sorted(sa ^ sb, key=str)
    max_abs = max((abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys), default=0.0)
    within = all(abs(a.get(k, 0.0) - b.get(k, 0.0)) <= atol + rtol * max(abs(a.get(k, 0.0)),
                                                                        abs(b.get(k, 0.0)))
                 for k in keys)
    if not diff_support:
        cls = "agree" if within else "coef_mismatch"
    else:
        def near(k):
            if threshold is None:
                return False
            mags = [abs(a.get(k, 0.0)), abs(b.get(k, 0.0))]
            return any(abs(m - threshold) <= margin * threshold for m in mags if m > ACTIVE_TOL)
        cls = "near_threshold" if all(near(k) for k in diff_support) else "support_mismatch"
    return {"class": cls, "max_abs_coef_diff": max_abs, "support_a": len(sa),
            "support_b": len(sb), "support_diff_terms": [str(k) for k in diff_support],
            "coef_margins": {str(k): [a.get(k, 0.0), b.get(k, 0.0)] for k in diff_support}}


def compare_arrays(x: np.ndarray, y: np.ndarray, rtol=1e-6, atol=1e-9) -> dict[str, Any]:
    if x.shape != y.shape:
        return {"class": "shape_mismatch", "shapes": [list(x.shape), list(y.shape)]}
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    same_inf = np.isinf(x) & np.isinf(y) & (np.sign(x) == np.sign(y))
    both_nan = (np.isnan(x) & np.isnan(y)) | same_inf
    with np.errstate(invalid="ignore"):
        d = np.where(both_nan, 0.0, np.abs(x - y))
    one_nan = (np.isnan(x) ^ np.isnan(y)) | (np.isinf(x) ^ np.isinf(y)) | (
        np.isinf(x) & np.isinf(y) & (np.sign(x) != np.sign(y)))
    if one_nan.any():
        return {"class": "mismatch", "nan_disagreement": int(one_nan.sum()),
                "max_abs": float("nan"), "max_rel": float("inf")}
    with np.errstate(invalid="ignore"):
        scale = np.where(both_nan, 0.0, np.maximum(np.abs(x), np.abs(y)))
    ok = bool(np.all(d <= atol + rtol * scale))
    rel = float(np.nanmax(d / np.maximum(scale, 1e-300))) if d.size else 0.0
    return {"class": "agree" if ok else "mismatch", "max_abs": float(np.nanmax(d)) if d.size
            else 0.0, "max_rel": rel}


def classify_case(coef_res: dict[str, Any], arrays: dict[str, dict]) -> dict[str, Any]:
    """Combine the coefficient verdict with intermediate-array verdicts (F-0010).

    The coefficient class takes precedence (it is the scientific claim). If the coefficients
    agree but any compared array (derivatives, forecast, ...) does not, the case is
    `output_mismatch`, never `agree`.
    """
    res = dict(coef_res)
    res.update(arrays)
    bad = sorted(k for k, v in arrays.items() if v.get("class") != "agree")
    missing = sorted(k for k, v in arrays.items() if v.get("class") == "missing_output")
    if res["class"] == "agree" and missing:
        res["class"] = "missing_output"
    if res["class"] == "agree" and bad:
        res["class"] = "output_mismatch"
    res["array_mismatches"] = bad
    return res


def write_reproducer(dirpath: Path, case_id: str, payload: dict) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    safe = case_id.replace("/", "__").replace("=", "-")
    p = dirpath / f"{safe}.json"
    payload = {"case_id": case_id, "triage": "unresolved", **payload}
    p.write_text(json.dumps(payload, indent=1, default=str))
    return p
