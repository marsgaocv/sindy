"""Torch prototype: same formulas as np_proto.py. Tensors on a caller-chosen device/dtype."""
from __future__ import annotations

import torch

from np_proto import poly_terms  # term enumeration is pure Python metadata, shared on purpose


def poly_features(X, parent, var):
    cols = []
    for i in range(len(parent)):
        if var[i] < 0:
            cols.append(torch.ones_like(X[..., 0]))
        elif parent[i] < 0:
            cols.append(X[..., var[i]])
        else:
            cols.append(cols[parent[i]] * X[..., var[i]])
    return torch.stack(cols, dim=-1)


def fd1(X, h, axis):
    X = X.movedim(axis, -1)
    d = torch.empty_like(X)
    d[..., 1:-1] = (X[..., 2:] - X[..., :-2]) / (2 * h)
    d[..., 0] = (-3 * X[..., 0] + 4 * X[..., 1] - X[..., 2]) / (2 * h)
    d[..., -1] = (3 * X[..., -1] - 4 * X[..., -2] + X[..., -3]) / (2 * h)
    return d.movedim(-1, axis)


def fd2(X, h, axis):
    X = X.movedim(axis, -1)
    d = torch.empty_like(X)
    d[..., 1:-1] = (X[..., 2:] - 2 * X[..., 1:-1] + X[..., :-2]) / h ** 2
    d[..., 0] = (2 * X[..., 0] - 5 * X[..., 1] + 4 * X[..., 2] - X[..., 3]) / h ** 2
    d[..., -1] = (2 * X[..., -1] - 5 * X[..., -2] + 4 * X[..., -3] - X[..., -4]) / h ** 2
    return d.movedim(-1, axis)


def _masked_solve(G, R, M):
    B, P, _ = G.shape
    Mf = M.to(G.dtype)
    A = G[:, None] * Mf[..., :, None] * Mf[..., None, :]
    A = A + torch.eye(P, dtype=G.dtype, device=G.device) * (1.0 - Mf)[..., None, :]
    rhs = R.transpose(1, 2) * Mf
    c, info = torch.linalg.solve_ex(A, rhs.unsqueeze(-1))
    c = c[..., 0]
    if bool((info != 0).any()):                                   # singular: min-norm fallback
        c = (torch.linalg.pinv(A) @ rhs.unsqueeze(-1))[..., 0]
    return (c * Mf).transpose(1, 2)


def stlsq(Theta, Y, threshold, alpha=0.05, max_iter=20):
    G = Theta.transpose(1, 2) @ Theta
    R = Theta.transpose(1, 2) @ Y
    B, P, D = R.shape
    M = torch.ones((B, D, P), dtype=torch.bool, device=Theta.device)
    Gr = G + alpha * torch.eye(P, dtype=G.dtype, device=G.device)
    it = 0
    for it in range(1, max_iter + 1):
        Xi = _masked_solve(Gr, R, M)
        newM = (Xi.transpose(1, 2).abs() >= threshold) & M
        if torch.equal(newM, M):           # host sync: data-dependent stopping rule
            M = newM
            break
        M = newM
    return _masked_solve(G, R, M), it, M


def rk4_rollout(x0, Xi, parent, var, dt, steps):
    Xi_b = Xi if Xi.dim() == 3 else Xi.unsqueeze(0)

    def f(x):
        return torch.einsum("bp,bpd->bd", poly_features(x, parent, var), Xi_b)
    out = [x0]
    x = x0
    for _ in range(steps):
        k1 = f(x); k2 = f(x + 0.5 * dt * k1); k3 = f(x + 0.5 * dt * k2); k4 = f(x + dt * k3)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(x)
    return torch.stack(out, dim=1)


def burgers_library(u, h):
    ux, uxx = fd1(u, h, axis=-2), fd2(u, h, axis=-2)
    u_, ux_, uxx_ = u[..., 0], ux[..., 0], uxx[..., 0]
    one = torch.ones_like(u_)
    th = torch.stack([one, u_, u_ ** 2, ux_, uxx_, u_ * ux_, u_ ** 2 * ux_, u_ * uxx_,
                      u_ ** 2 * uxx_], dim=-1)
    return th.reshape(th.shape[:-3] + (-1, 9))
