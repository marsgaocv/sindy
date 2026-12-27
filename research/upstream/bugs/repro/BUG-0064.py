"""Weak test-function integrals lose accuracy for large p (binomial-expansion cancellation, LD-C19)."""
import math
import numpy as np
from _common import header, result

ps = header("BUG-0064", "weak test-function integral round-off grows with p")
rel = {}
for p in (4, 16, 32):
    np.random.seed(0)
    lib = ps.WeakPDELibrary(spatiotemporal_grid=np.linspace(0, 1, 200), K=5, p=p)
    ends = lib._phi_int(np.array([-1.0, 1.0]), 0, p)
    val = ends[1] - ends[0]
    # Independent: int_{-1}^{1} (1-x^2)^p dx = sqrt(pi) Gamma(p+1) / Gamma(p+3/2)
    exact = math.exp(0.5 * math.log(math.pi) + math.lgamma(p + 1) - math.lgamma(p + 1.5))
    rel[p] = abs(val - exact) / exact
    print(f"p={p}: binomial-expansion integral {val:.15g}; exact {exact:.15g}; rel error {rel[p]:.1e}")
print("claim (LD-C19): ~7.6e-13 at p=16, ~2.5e-8 at p=32 (weight-sum relative error)")
result(rel[32] > 1e-10 and rel[32] > 1e3 * max(rel[4], 1e-16))
