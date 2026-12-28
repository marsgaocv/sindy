"""M6.5c: representative default fits, saved for a bitwise comparison between two source trees.

    PYTHONPATH=<tree>/src python default_fits_bitwise.py OUT.npz      # once per tree
    python default_fits_bitwise.py --compare A.npz B.npz              # byte equality per key

Covers STLSQ (sindy.fit default), SR3, Lasso, Ensemble(seed), well-posed ConstrainedSR3,
DiscreteSINDy, a state context forecast (tune=False) and a tuned context forecast
(tune=True, default n_bootstrap), plus the status messages and states as strings."""
import sys
import warnings

import numpy as np


def run(out):
    import sindy
    from sindy.optimizers import ConstrainedSR3
    rng = np.random.default_rng(0)
    t = np.arange(0, 10, 0.01)
    x = np.c_[np.cos(t) * np.exp(-0.05 * t), -np.sin(t) * np.exp(-0.05 * t)]
    xn = x + 0.01 * rng.normal(size=x.shape)
    arrays = {}

    def keep(name, m):
        arrays[name + "/coef"] = np.asarray(m.coefficients)
        arrays[name + "/state"] = np.array(str(m.status.solver.state))
        arrays[name + "/summary"] = np.array(m.summary())
        arrays[name + "/message"] = np.array(str(m.status.solver.message))
        arrays[name + "/sim"] = np.asarray(m.forecast(x[0], t=t[:200]).states)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        keep("stlsq", sindy.fit(xn, dt=0.01))
        keep("sr3", sindy.SINDy(optimizer=sindy.SR3()).fit(xn, dt=0.01))
        keep("lasso", sindy.SINDy(optimizer=sindy.Lasso(alpha=1e-3)).fit(xn, dt=0.01))
        keep("ensemble", sindy.SINDy(optimizer=sindy.Ensemble(optimizer=sindy.STLSQ(), seed=0))
             .fit(xn, dt=0.01))
        p = len(sindy.Polynomial(2).terms(2))
        c = np.zeros((1, p * 2))
        c[0, 1 * 2 + 1] = 1.0                    # ξ[x0-term, target 1] = -1
        keep("csr3", sindy.SINDy(optimizer=ConstrainedSR3(constraint_lhs=c,
                                                          constraint_rhs=np.array([-1.0])))
             .fit(xn, dt=0.01))
        d = sindy.DiscreteSINDy().fit(xn)
        arrays["discrete/coef"] = np.asarray(d.coefficients)
        cf = sindy.forecast(xn[:600], horizon=100, dt=0.01)
        arrays["forecast/states"] = cf.states
        arrays["forecast/message"] = np.array(cf.status.message)
        ct = sindy.forecast(xn[:600], horizon=100, dt=0.01, tune=True)
        arrays["forecast_tuned/states"] = ct.states
        arrays["forecast_tuned/chosen"] = np.array(ct.selection.chosen)
        arrays["forecast_tuned/n_fits"] = np.array(ct.selection.n_fits)
        z = 1.05 ** np.arange(200)[:, None]
        cz = sindy.forecast(z, horizon=1000, kind="history", dt=0.1, library=sindy.Polynomial(1),
                            optimizer=sindy.STLSQ(threshold=1e-6))
        arrays["history_diverge/states"] = cz.states
        arrays["history_diverge/message"] = np.array(cz.status.message)
    np.savez(out, **arrays)
    print(f"{len(arrays)} arrays -> {out}")


def compare(a, b):
    A, B = np.load(a), np.load(b)
    def same(x, y):          # bitwise, NaN positions included (diverged forecasts are NaN)
        return x.dtype == y.dtype and x.shape == y.shape and (
            x.tobytes() == y.tobytes())
    bad = [k for k in sorted(set(A) | set(B))
           if k not in A or k not in B or not same(A[k], B[k])]
    for k in sorted(set(A) | set(B)):
        print(("DIFF " if k in bad else "same ") + k)
    print(f"{len(bad)} of {len(set(A) | set(B))} arrays differ")
    return bad


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(1 if compare(sys.argv[2], sys.argv[3]) else 0)
    run(sys.argv[1])
