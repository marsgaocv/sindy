"""NumPy/SciPy prototype. Arrays: X (..., N, D); Theta (..., N, P); Xi (..., P, D)."""
from __future__ import annotations

import itertools

import numpy as np


def poly_terms(dim: int, degree: int, include_bias: bool = True):
    """Exponent rows, plus (parent, var) recurrence indices (parent=-1 means the constant 1)."""
    terms, parent, var = [], [], []
    index = {}
    for deg in range(0 if include_bias else 1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(dim), deg):
            e = [0] * dim
            for c in combo:
                e[c] += 1
            index[combo] = len(terms)
            terms.append(e)
            if deg == 0:
                parent.append(-1); var.append(-1)
            else:
                parent.append(index.get(combo[:-1], -1)); var.append(combo[-1])
    return np.array(terms, dtype=np.int64), np.array(parent), np.array(var)


def poly_features(X, parent, var):
    P = len(parent)
    out = np.empty(X.shape[:-1] + (P,), dtype=X.dtype)
    for i in range(P):           # recurrence; P sequential column products (no power tables)
        if var[i] < 0:
            out[..., i] = 1.0
        elif parent[i] < 0:
            out[..., i] = X[..., var[i]]
        else:
            out[..., i] = out[..., parent[i]] * X[..., var[i]]
    return out


def fd1(X, h, axis):
    X = np.moveaxis(X, axis, -1)
    d = np.empty_like(X)
    d[..., 1:-1] = (X[..., 2:] - X[..., :-2]) / (2 * h)
    d[..., 0] = (-3 * X[..., 0] + 4 * X[..., 1] - X[..., 2]) / (2 * h)
    d[..., -1] = (3 * X[..., -1] - 4 * X[..., -2] + X[..., -3]) / (2 * h)
    return np.moveaxis(d, -1, axis)


def fd2(X, h, axis):
    X = np.moveaxis(X, axis, -1)
    d = np.empty_like(X)
    d[..., 1:-1] = (X[..., 2:] - 2 * X[..., 1:-1] + X[..., :-2]) / h ** 2
    d[..., 0] = (2 * X[..., 0] - 5 * X[..., 1] + 4 * X[..., 2] - X[..., 3]) / h ** 2
    d[..., -1] = (2 * X[..., -1] - 5 * X[..., -2] + 4 * X[..., -3] - X[..., -4]) / h ** 2
    return np.moveaxis(d, -1, axis)


def _masked_solve(G, R, M):
    """Solve per (batch, target) restricted systems. G (B,P,P), R (B,P,D), M (B,D,P) bool."""
    B, P, _ = G.shape
    D = R.shape[-1]
    Mf = M.astype(G.dtype)
    A = G[:, None] * Mf[..., :, None] * Mf[..., None, :]          # (B,D,P,P)
    A = A + np.eye(P, dtype=G.dtype) * (1.0 - Mf)[..., None, :]
    rhs = np.swapaxes(R, 1, 2) * Mf                                 # (B,D,P)
    try:
        c = np.linalg.solve(A, rhs[..., None])[..., 0]               # batched LU
    except np.linalg.LinAlgError:                                    # singular: min-norm fallback
        c = (np.linalg.pinv(A) @ rhs[..., None])[..., 0]
    return np.swapaxes(c * Mf, 1, 2)                                # (B,P,D)


def stlsq(Theta, Y, threshold, alpha=0.05, max_iter=20):
    """Batched STLSQ. Theta (B,N,P), Y (B,N,D) -> Xi (B,P,D), iterations used."""
    G = np.swapaxes(Theta, 1, 2) @ Theta                            # cached sufficient statistics
    R = np.swapaxes(Theta, 1, 2) @ Y
    B, P, D = R.shape
    M = np.ones((B, D, P), dtype=bool)
    Gr = G + alpha * np.eye(P, dtype=G.dtype)
    it = 0
    for it in range(1, max_iter + 1):
        Xi = _masked_solve(Gr, R, M)
        newM = np.abs(np.swapaxes(Xi, 1, 2)) >= threshold
        newM &= M
        if np.array_equal(newM, M):
            M = newM
            break
        M = newM
    return _masked_solve(G, R, M), it, M                           # unbiased LS on final support


def stlsq_lstsq(Theta, Y, threshold, alpha=0.05, max_iter=20):
    """Numerical-method variant: QR/SVD-based ridge via augmented lstsq per restricted problem
    (avoids squaring the condition number). Same objective and stopping rule."""
    B, N, P = Theta.shape
    D = Y.shape[-1]
    Xi = np.zeros((B, P, D), dtype=Theta.dtype)
    for b in range(B):
        for d in range(D):
            S = np.ones(P, dtype=bool)
            for _ in range(max_iter):
                A = np.vstack([Theta[b][:, S], np.sqrt(alpha) * np.eye(S.sum())])
                y = np.concatenate([Y[b, :, d], np.zeros(S.sum())])
                c = np.zeros(P); c[S] = np.linalg.lstsq(A, y, rcond=None)[0]
                newS = S & (np.abs(c) >= threshold)
                if np.array_equal(newS, S):
                    break
                S = newS
            if S.any():
                Xi[b, S, d] = np.linalg.lstsq(Theta[b][:, S], Y[b, :, d], rcond=None)[0]
    return Xi


def rk4_rollout(x0, Xi, parent, var, dt, steps):
    """x0 (B,D), Xi (B,P,D) or (P,D). Returns (B, steps+1, D)."""
    Xi_b = Xi if Xi.ndim == 3 else Xi[None]

    def f(x):
        return np.einsum("bp,bpd->bd", poly_features(x, parent, var), Xi_b)
    out = np.empty((x0.shape[0], steps + 1, x0.shape[1]), dtype=x0.dtype)
    x = out[:, 0] = x0
    for k in range(steps):
        k1 = f(x); k2 = f(x + 0.5 * dt * k1); k3 = f(x + 0.5 * dt * k2); k4 = f(x + dt * k3)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[:, k + 1] = x
    return out


def burgers_library(u, h):
    """u (..., T, X, 1) -> Theta (..., T*X, 9) in PySINDy PDELibrary order."""
    ux, uxx = fd1(u, h, axis=-2), fd2(u, h, axis=-2)
    u_, ux_, uxx_ = u[..., 0], ux[..., 0], uxx[..., 0]
    one = np.ones_like(u_)
    cols = [one, u_, u_ ** 2, ux_, uxx_, u_ * ux_, u_ ** 2 * ux_, u_ * uxx_, u_ ** 2 * uxx_]
    th = np.stack(cols, axis=-1)
    return th.reshape(th.shape[:-3] + (-1, 9))
