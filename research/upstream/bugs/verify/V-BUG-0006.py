"""V-BUG-0006: FD(d=2, order=3) convergence rate. Independent: analytic f''=-exp(t)... use
f = exp(sin t), f'' = exp(sin t)(cos^2 t - sin t); also stencil-size argument: 4 points for d=2 give at most order 2."""
import numpy as np, pysindy as ps
print("pysindy", ps.__file__)
f = lambda t: np.exp(np.sin(t)); f2 = lambda t: np.exp(np.sin(t)) * (np.cos(t)**2 - np.sin(t))
rates = {}
for order in [2, 3, 4]:
    errs = []
    Ns = [101, 201, 401]
    for N in Ns:
        t = np.linspace(0, 2, N)
        fd = ps.FiniteDifference(d=2, order=order)
        d2 = fd(f(t)[:, None], t)[:, 0]
        sl = slice(N // 4, 3 * N // 4)
        errs.append(np.max(np.abs(d2[sl] - f2(t[sl]))))
    r = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    rates[order] = r; print(f"order={order} n_stencil={fd.n_stencil} errs={['%.2e'%e for e in errs]} rates={np.round(r,2)}")
print("VERDICT-CHECK:", "CONFIRMS" if abs(rates[3][1] - 2) < 0.3 and abs(rates[4][1] - 4) < 0.5 else "REFUTES")
