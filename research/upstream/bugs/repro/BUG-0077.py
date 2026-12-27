"""TrappingSR3 'local' objective adds nonlin_ens_loss twice and never cubic_ens_loss (OP-B-16)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable
from _lorenz import data

ps = header("BUG-0077", "TrappingSR3 local objective double-counts one term and omits another")
if not hasattr(ps, "TrappingSR3"):
    not_applicable("TrappingSR3 not importable")
Th, dX = data()
opt = ps.TrappingSR3(method="local", _n_tgts=3, _include_bias=True, eta=1.0, alpha=1.0,
                     beta=1.0, max_iter=2, reg_weight_lam=0.0)
_, exc, _ = call(opt.fit, Th, dX)
if exc is not None:
    print("fit:", fmt_exc(exc)); result(False)
coef = opt.coef_.T.copy()  # (n_features, n_targets)
coef[4:, :] += 0.1 * np.random.default_rng(0).standard_normal((6, 3))  # make the cubic term clearly nonzero
Z = np.zeros((3, 3))
def f(alpha, beta):
    opt.alpha, opt.beta = alpha, beta
    return opt._objective(Th, dX, coef, Z, Z, 0)
# Independent: with A = PW, the documented objective is S + L1 + Q/alpha + H/beta, where
# Q = 0.5*sum(Qijk^2) and H = 0.5*sum(H0tilde^2) are the projections of the quadratic coefficients.
# Probing the 1/alpha and 1/beta dependence by finite differences isolates each term's weight.
f0 = f(1.0, 1.0)
dQ = f(0.5, 1.0) - f0  # = Q * (2 - 1) if Q/alpha is counted once
dH = f(1.0, 0.5) - f0  # = H if H/beta is included
Qijk = np.einsum("abcde,ed", opt.PQ_, coef)  # mod_matrix = I, so P = I
Q = 0.5 * np.sum(Qijk**2)
Hs = Qijk + np.einsum("ijk->jki", Qijk) + np.einsum("ijk->kij", Qijk)  # symmetric sum (P = I)
H = 0.5 * np.sum(Hs**2)
print(f"Q (by hand from PQ_ and coef) = {Q:.6e}; objective change when 1/alpha doubles: {dQ:.6e} "
      f"(ratio {dQ / Q:.3f}, expected 1)")
print(f"H (by hand, symmetric part) = {H:.6e}; objective change when 1/beta doubles: {dH:.6e} (expected {H:.6e})")
result(Q > 0 and H > 1e-6 and abs(dQ / Q - 2) < 1e-6 and dH == 0.0)
