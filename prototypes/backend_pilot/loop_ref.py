"""Scalar-loop NumPy reference (correctness oracle): one trajectory, one target, one column at a
time, explicit Python loops, augmented-lstsq ridge (no normal equations)."""
from __future__ import annotations

import numpy as np


def poly_features(x, terms):
    """x (N, D), terms (P, D) exponents -> (N, P), explicit loops."""
    N, P = x.shape[0], len(terms)
    out = np.ones((N, P))
    for i in range(P):
        for j, e in enumerate(terms[i]):
            for _ in range(e):
                out[:, i] *= x[:, j]
    return out


def fd1(x, h):
    n = len(x)
    d = np.empty(n)
    for i in range(1, n - 1):
        d[i] = (x[i + 1] - x[i - 1]) / (2 * h)
    d[0] = (-3 * x[0] + 4 * x[1] - x[2]) / (2 * h)
    d[-1] = (3 * x[-1] - 4 * x[-2] + x[-3]) / (2 * h)
    return d


def stlsq_one(theta, y, threshold, alpha, max_iter):
    P = theta.shape[1]
    S = np.ones(P, dtype=bool)
    for _ in range(max_iter):
        k = int(S.sum())
        A = np.vstack([theta[:, S], np.sqrt(alpha) * np.eye(k)])
        c = np.zeros(P)
        c[S] = np.linalg.lstsq(A, np.concatenate([y, np.zeros(k)]), rcond=None)[0]
        newS = S & (np.abs(c) >= threshold)
        if np.array_equal(newS, S):
            break
        S = newS
    xi = np.zeros(P)
    if S.any():
        xi[S] = np.linalg.lstsq(theta[:, S], y, rcond=None)[0]
    return xi


def fit_independent(X, h, terms, threshold, alpha=0.05, max_iter=20):
    """X (B, N, D) -> Xi (B, P, D) by scalar loops over trajectories and targets."""
    B, N, D = X.shape
    Xi = np.zeros((B, len(terms), D))
    for b in range(B):
        th = poly_features(X[b], terms)
        for d in range(D):
            Xi[b, :, d] = stlsq_one(th, fd1(X[b, :, d], h), threshold, alpha, max_iter)
    return Xi
