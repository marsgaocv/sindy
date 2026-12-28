"""WrappedOptimizer.predict disagrees with the model's own coefficients (M6 review M6-R12).

PySINDy's WrappedOptimizer.predict calls the inner MultiOutputRegressor, i.e. the regressor
as fitted inside BaseOptimizer.fit: before unbiasing, and on the normalized columns when
normalize_columns=True. coef_ (what coefficients(), equations() and simulate() use) is the
unbiased, de-normalized result. SINDy.predict (= x_dot model) therefore disagrees with the
printed model.

Independent check: linear system x' = A x, library PolynomialLibrary(degree=1,
include_bias=False), so Θ(x) = x exactly (checked through the feature names). The prediction
implied by the model's own coefficients is x @ coefficients().T, computed by hand. REPRODUCED
when SINDy.predict differs from it by more than 1e-6 relative to the derivative scale in
either configuration (ElasticNet with the default unbias=True; Ridge with
normalize_columns=True)."""
import numpy as np
from scipy.linalg import expm
from _common import header, call, fmt_exc, result

ps = header("BUG-0083", "WrappedOptimizer.predict uses the inner regressor, not coef_")
from sklearn.linear_model import ElasticNet, Ridge  # noqa: E402

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
dt, n = 0.01, 1000
step = expm(A * dt)
x = np.empty((n, 2))
x[0] = [2.0, 0.0]
for k in range(n - 1):
    x[k + 1] = step @ x[k]
x = x * [1.0, 50.0]                      # unequal column scales (normalization matters)
Ad = A * np.array([[1.0, 1 / 50.0], [50.0, 1.0]])        # z = S x: z' = S A S^-1 z
dx_true = x @ Ad.T
scale = float(np.abs(dx_true).max())

worst = 0.0
for name, opt in (("ElasticNet(alpha=0.1), unbias=True",
                   ps.WrappedOptimizer(ElasticNet(alpha=0.1, fit_intercept=False,
                                                  max_iter=10000))),
                  ("Ridge(alpha=1e-3), normalize_columns=True",
                   ps.WrappedOptimizer(Ridge(alpha=1e-3, fit_intercept=False),
                                       normalize_columns=True))):
    m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1, include_bias=False),
                 optimizer=opt)
    _, exc, _ = call(m.fit, x, t=dt)
    if exc is not None:
        result(False, f"{name}: fit failed: {fmt_exc(exc)}")
    names = list(m.get_feature_names())
    assert names == ["x0", "x1"], names               # Θ(x) = x
    coef = np.asarray(m.coefficients())               # (2 targets, 2 features)
    implied = x @ coef.T                              # hand-computed Θ · Ξ
    pred, exc, _ = call(m.predict, x)
    if exc is not None:
        result(False, f"{name}: predict failed: {fmt_exc(exc)}")
    d = float(np.abs(np.asarray(pred) - implied).max())
    worst = max(worst, d / scale)
    print(f"{name}: coefficients {np.round(coef, 4).tolist()} (truth {np.round(Ad, 4).tolist()}); "
          f"max |predict - x @ coef.T| = {d:.3g} (derivative scale {scale:.3g}); "
          f"max |x @ coef.T - true x'| = {np.abs(implied - dx_true).max():.3g}")
result(worst > 1e-6, f"worst relative disagreement {worst:.3g}: predict is not the model whose "
       "coefficients are reported")
