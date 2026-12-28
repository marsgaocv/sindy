"""M5c variant specifications shared by both adapters (NumPy only; runs in sindy-dev and
sindy-ref). Protocol entries name terms canonically (output index, exponents over the inputs:
states then controls), so constraint matrices and penalty weights are built from each side's
own term list and cannot depend on a column-order assumption.

  constraints: [{"coef": [[output, [exponents], value], ...], "rhs": r}, ...]
  weights:     {"rule": "degree", "scale": s}  ->  weight(term) = s * total degree (bias 0)
  sparse_ind:  {"rule": "degree_ge", "value": k} -> columns whose total degree >= k
"""
from __future__ import annotations

import numpy as np


def _index(terms):
    idx = {tuple(int(v) for v in t): i for i, t in enumerate(terms)}
    if len(idx) != len(terms):
        raise ValueError("duplicate canonical terms; cannot address columns by term")
    return idx


def constraint_matrix(spec, terms, n_out):
    """(C, d) in "feature" order (column p * n_out + output) for the canonical term list."""
    idx = _index(terms)
    c = np.zeros((len(spec), len(terms) * n_out))
    d = np.zeros(len(spec))
    for r, row in enumerate(spec):
        for out, exps, val in row["coef"]:
            c[r, idx[tuple(int(v) for v in exps)] * n_out + int(out)] += float(val)
        d[r] = float(row["rhs"])
    return c, d


def to_target_order(c, n_features):
    """feature order (p * D + d) -> target order (d * P + p)."""
    m, k = c.shape
    return c.reshape(m, n_features, k // n_features).transpose(0, 2, 1).reshape(m, k)


def term_weights(spec, terms, n_out):
    """(P, D) weights from a rule over the canonical terms."""
    if spec["rule"] != "degree":
        raise ValueError(f"unknown weight rule {spec['rule']!r}")
    deg = np.array([sum(int(v) for v in t) for t in terms], dtype=np.float64)
    return float(spec["scale"]) * np.repeat(deg[:, None], n_out, axis=1)


def sparse_columns(spec, terms):
    if spec["rule"] != "degree_ge":
        raise ValueError(f"unknown sparse_ind rule {spec['rule']!r}")
    return [i for i, t in enumerate(terms) if sum(int(v) for v in t) >= int(spec["value"])]
