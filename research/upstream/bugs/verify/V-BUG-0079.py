"""Independent check for BUG-0079. Contract (sklearn): fit must not modify __init__ params; verbose
defaults to False. Own check: capture stdout of fit; then refit the same estimator on a library with
MORE features and test, against an independent NumPy least-squares reference, whether the models for
the new features are computed at all (stale model_subset). SINDyPI model i regresses Theta[:, i] on the
other columns; with lam=0 (L1 weight 0) each column of the true answer is the LS fit with xi_i = 0."""
import contextlib, io, numpy as np, pysindy as ps, warnings
warnings.simplefilter("ignore")
print("numpy", np.__version__, "pysindy", ps.__file__)
rng = np.random.default_rng(1)
opt = ps.SINDyPI(reg_weight_lam=1e-6, tol=1e-8)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    opt.fit(rng.standard_normal((80, 4)), np.zeros((80, 4)))
nlines = len([l for l in buf.getvalue().splitlines() if l.strip()])
print("stdout lines during first fit (verbose=%r): %d" % (getattr(opt, "verbose", None), nlines))
print("model_subset after first fit:", opt.get_params()["model_subset"])
# Refit with 6 features where columns 4,5 are exact linear combinations of others.
Th = rng.standard_normal((80, 6)); Th[:, 4] = Th[:, 0] + 2 * Th[:, 1]; Th[:, 5] = Th[:, 2] - Th[:, 3]
with contextlib.redirect_stdout(io.StringIO()):
    opt.fit(Th, np.zeros((80, 6)))
coef = np.asarray(opt.coef_)  # (n_models, n_features); row i is model for feature i
print("coef_ shape after refit:", coef.shape)
# independent reference for model 4: Th[:,4] = Th @ xi with xi_4 = 0 -> residual ~ 0 achievable
for i in (4, 5):
    others = [j for j in range(6) if j != i]
    xi, *_ = np.linalg.lstsq(Th[:, others], Th[:, i], rcond=None)
    r_ref = np.linalg.norm(Th[:, i] - Th[:, others] @ xi)
    r_ps = np.linalg.norm(Th[:, i] - Th @ coef[i])
    print(f"model {i}: NumPy LS residual {r_ref:.2e}; pysindy residual {r_ps:.2e}; row all-zero: {not np.any(coef[i])}")
stale = not np.any(coef[4]) and not np.any(coef[5])
print(f"printing={nlines>0}, stale subset makes refit models 4,5 silently zero={stale}")
print("VERDICT-CHECK:", "CONFIRMS" if nlines > 0 and stale else ("PARTIAL" if nlines > 0 or stale else "REFUTES"))
