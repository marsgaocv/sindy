"""Executes every 'before' snippet quoted in docs/reviews/M8b_API_NAMING_REVIEW.md (current API)."""
import warnings; warnings.simplefilter("ignore")
import numpy as np
from scipy.integrate import solve_ivp
import sindy

def lorenz(t, s): x, y, z = s; return [10*(y-x), x*(28-z)-y, x*y-8/3*z]
dt = 0.002; t = dt*np.arange(3000)
X = solve_ivp(lorenz, (0, t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-10, atol=1e-10).y.T
X2 = solve_ivp(lorenz, (0, t[-1]), [5, -3, 20], t_eval=t, rtol=1e-10, atol=1e-10).y.T
x0 = np.array([5.0, -3.0, 20.0])

# U1 basic
model = sindy.fit(X, dt=dt, feature_names=["x", "y", "z"])
model.print(); eq = model.equations(); Xi = model.coefficients
pred = model.forecast(x0, steps=250); pred.states; pred.status.ok
sim = sindy.simulate(model.rhs(), x0, t[:251]); assert np.allclose(sim.states[0], x0)
assert pred.states.shape[0] == 250                     # forecast drops x0
# U2 configure
m2 = sindy.SINDy(library=sindy.Polynomial(degree=2), optimizer=sindy.STLSQ(threshold=0.05),
                 differentiation=sindy.FiniteDifference(order=4)).fit(X, dt=dt)
# U3 irregular time, noisy data
ti = np.sort(np.r_[0, np.random.default_rng(0).uniform(0, t[-1], 2998), t[-1]])
Xi_ = solve_ivp(lorenz, (0, ti[-1]), [-8, 8, 27], t_eval=ti, rtol=1e-10, atol=1e-10).y.T
m3 = sindy.fit(Xi_, t=ti)
Xn = X + 0.01*np.random.default_rng(1).standard_normal(X.shape)
m3b = sindy.fit(Xn, dt=dt, differentiation=sindy.SmoothedFiniteDifference(window_length=11, polyorder=3))
d1 = sindy.FiniteDifference(order=2, d=1)(X, dt)
d2 = sindy.SavitzkyGolay(left=0.01, right=0.01, order=3)(X, dt)
d3 = sindy.finite_difference(X, dt=dt)
# U4 multiple trajectories
m4a = sindy.fit([X, X2], dt=dt)                                   # shared
m4b = sindy.fit([X, X2], dt=dt, mode="independent")
m4b.coefficients[1]; m4b.equations(trajectory=1); m4b.forecast(x0, steps=10, trajectory=1)
m4c = sindy.fit([X, X2], dt=dt, mode="shared_support")
m4d = sindy.fit([X, X2], dt=dt, weights="trajectories")
# U5 controls
tc = np.linspace(0, 10, 2001); u = np.sin(tc)[:, None]
xc = solve_ivp(lambda s, v: [v[1], -v[0] - 0.1*v[1] + np.sin(s)], (0, 10), [1, 0], t_eval=tc,
               rtol=1e-10, atol=1e-10).y.T
m5 = sindy.SINDy().fit(xc, t=tc, u=u, feature_names=["x", "v"], control_names=["u"])
tf = np.linspace(0, 2, 201)
f5 = m5.forecast(np.array([1.0, 0.0]), t=tf, u=np.sin(tf)[:, None], control="zoh")
assert f5.states.shape[0] == 200
uf = sindy.interpolate_control(tf, np.sin(tf)[:, None], kind="linear")
# U6 discrete map
k = np.arange(200); Xd = np.c_[0.9**k, 0.5**k]
m6 = sindy.DiscreteSINDy().fit(Xd); f6 = m6.forecast(Xd[0], 20); assert f6.t[0] == 1
# U7 delay model
y = X[:, :1]
hist = sindy.HistoryModel(lags=2).fit(y, dt=dt, feature_names=["x"])
p7 = hist.forecast(y[-2:], steps=50)
# U8 context forecast
p8 = sindy.forecast(X[:2000], horizon=64, dt=dt); p8.states; p8.model; p8.latency.total
# U9 tuning
m9 = sindy.fit(X, dt=dt, tune=True, objective="discovery", n_bootstrap=0, budget=40)
rep = m9.selection; rep.chosen; rep.summary_lines(); rep.selection["n_eligible"]
# U10 PDE
x = np.linspace(0, 2*np.pi, 64, endpoint=False); tp = np.arange(0, 1, 0.01)
up = np.sin(x[None, :] - tp[:, None]) + 0.0*tp[:, None]           # u_t = -u_x
g = sindy.Grid(x, periodic=True)
lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=2)
m10 = sindy.SINDy(lib, sindy.STLSQ(threshold=0.05)).fit(up[..., None], dt=0.01, grid=g)
m10.print()
ux = sindy.pde.derivative_along(up[..., None], g, "x", d=1, order=4)
uc = sindy.to_canonical(up.T, "xt")
# U11 weak
m11 = sindy.SINDy(sindy.WeakPDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=2,
                                        n_windows=40), sindy.STLSQ(threshold=0.05)).fit(up[..., None], dt=0.01, grid=g)
# U12 ensemble
ens = sindy.Ensemble(sindy.STLSQ(threshold=0.1), library_ensemble=True, n_candidates_to_drop=2,
                     n_models=10, seed=0)
m12 = sindy.fit(X, dt=dt, optimizer=ens); m12.ensemble["inclusion"]; m12.ensemble["coef_list"]
# U13 constraints, keep terms, SR3 at a threshold
P = len(m2.term_names); D = 3
C = np.zeros((1, P*D)); C[0, 1*D + 0] = 1.0                       # coefficient of term 1 in eq x
opt = sindy.ConstrainedSR3(lam=0.01, constraint_lhs=C, constraint_rhs=np.array([-10.0]))
m13 = sindy.SINDy(library=sindy.Polynomial(2), optimizer=opt).fit(X, dt=dt)
m13.status.solver.constraint_residual
o2 = sindy.STLSQ(threshold=0.1, sparse_ind=tuple(range(4, P)))
o3 = sindy.SR3(lam=sindy.SR3.l0_weight(0.1, nu=1.0), nu=1.0)
# U14 save/load
import tempfile, os
p = os.path.join(tempfile.mkdtemp(), "m.json"); sindy.save(model, p); sindy.load(p)
# U15 scoring
model.score(X2, dt=dt); model.rollout_error(X2[:200], dt=dt)["nrmse"]
# U16 building blocks
Theta = sindy.Polynomial(2).transform(X); r = sindy.STLSQ(threshold=0.1).fit(Theta, d1[:]); r.coef
# Library composition
lib2 = sindy.Polynomial(2) + sindy.Subset(sindy.Fourier(1), (0, 1)); lib3 = sindy.Polynomial(2) + sindy.Fourier(1).on([0, 1])
print("ALL BEFORE EXAMPLES OK")
