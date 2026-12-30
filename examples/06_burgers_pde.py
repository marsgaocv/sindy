"""Discover the viscous Burgers equation u_t = -u u_x + nu u_xx from a space-time field.

I have snapshots of a 1-D field on a periodic domain and want its governing PDE. I compare
the strong form (pointwise spatial derivatives) with the weak form (integrals against test
functions) on clean data and with 1 % and 5 % measurement noise, then check whether the
learned PDE reproduces the field when integrated forward, including past the training window.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import sindy

NU = 0.1

# ---- ground truth: dealiased pseudo-spectral Burgers solver, fine adaptive steps ----
nx, L = 256, 4 * np.pi
x = L * np.arange(nx) / nx
k = 2 * np.pi * np.fft.rfftfreq(nx, d=L / nx)


def burgers_hat(_, z):
    uh = z[:k.size] + 1j * z[k.size:]
    u = np.fft.irfft(uh, n=nx)
    d = -np.fft.rfft(u * np.fft.irfft(1j * k * uh, n=nx)) * (k < 2 / 3 * k.max()) - NU * k**2 * uh
    return np.concatenate([d.real, d.imag])


dt = 0.05
t_all = dt * np.arange(401)                    # 0 ... 20; fit on 0 ... 10, hold out 10 ... 20
uh0 = np.fft.rfft(np.sin(x / 2) + 0.5 * np.cos(x) + 0.5)
sol = solve_ivp(burgers_hat, (0, t_all[-1]), np.concatenate([uh0.real, uh0.imag]), t_eval=t_all,
                method="DOP853", rtol=1e-10, atol=1e-12)
U_all = np.fft.irfft(sol.y[:k.size] + 1j * sol.y[k.size:], n=nx, axis=0).T   # (T, X)
n_fit = 201
t = t_all[:n_fit]
u = U_all[:n_fit, :, None]                     # field layout (T, X, channels)
rng = np.random.default_rng(0)
data = {"clean": u}
for lvl in (0.01, 0.05):
    data[f"{lvl:.0%} noise"] = u + lvl * u.std() * rng.standard_normal(u.shape)

grid = sindy.Grid(x, periodic=True)
opt = sindy.STLSQ(threshold=0.05, alpha=1e-5)          # small ridge, taken from docs/pde.md
libraries = {"strong": sindy.PDELibrary(),             # cubic in u, derivatives up to u_xx
             "weak": sindy.WeakPDELibrary(n_windows=200, window=(31, 51))}
models = {}
for form, lib in libraries.items():
    for label, field in data.items():
        models[form, label] = sindy.fit(field, t, grid=grid, library=lib, optimizer=opt)
        print(f"{form:6s} {label:9s} u' = {models[form, label].equations(precision=4)[0]}")

# ---- truth-free check of alpha: lowering it further must not change the weak-form equations ----
opt_small = sindy.STLSQ(threshold=0.05, alpha=1e-6)
for label, field in data.items():
    m = sindy.fit(field, t, grid=grid, library=libraries["weak"], optimizer=opt_small)
    same = m.equations(precision=3) == models["weak", label].equations(precision=3)
    print(f"weak {label:9s} alpha=1e-6: u' = {m.equations(precision=3)[0]}   (unchanged: {same})")

# ---- coefficient checks against the true PDE ----
truth = {"u u_x": -1.0, "u_xx": NU}
results = {}
print(f"\n{'form':6s} {'data':9s} {'support':8s} {'err(u u_x)':>11s} {'err(u_xx)':>10s} {'#terms':>6s}")
for (form, label), m in models.items():
    c = {n: v for n, v in zip(m.term_names, m.coefficients()[:, 0]) if v != 0}
    support_ok = set(c) == set(truth)
    errs = [abs(c.get(n, 0.0) - v) / abs(v) for n, v in truth.items()]
    results[form, label] = (support_ok, errs, c)
    print(f"{form:6s} {label:9s} {str(support_ok):8s} {errs[0]:11.2e} {errs[1]:10.2e} {len(c):6d}")

# ---- forward integration of the learned PDE (method of lines) ----
# The package cannot simulate PDE models (NotImplementedError; docs/pde.md). Workaround: use
# the field-derivative prediction model(field) as the right-hand side of solve_ivp.
best = models["weak", "5% noise"]
rhs = lambda _, v: best(v[None, :, None])[0, :, 0]     # u_t on a single snapshot (1, X, 1)
mol = solve_ivp(rhs, (0, t_all[-1]), U_all[0], t_eval=t_all, method="RK45", rtol=1e-6, atol=1e-8)
U_model = mol.y.T
rel = np.linalg.norm(U_model - U_all, axis=1) / np.linalg.norm(U_all, axis=1)
print(f"\nweak/5%-noise model integrated from u(0): relative L2 error "
      f"{rel[n_fit - 1]:.2e} at t=10 (end of fit), {rel[-1]:.2e} at t=20 (held out)")

# ---- figure ----
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"), exist_ok=True)
fig, ax = plt.subplots(1, 4, figsize=(17, 4), gridspec_kw={"width_ratios": [1, 1, 1, 1.2]})
ext = [x[0], x[-1], t_all[0], t_all[-1]]
vmax = np.abs(U_all).max()
for a, F, title in [(ax[0], U_all, "truth u(x, t)"),
                    (ax[1], U_model, "learned PDE (weak form, 5 % noise)\nintegrated from u(x, 0)"),
                    (ax[2], U_model - U_all, "model - truth")]:
    lim = vmax if a is not ax[2] else np.abs(U_model - U_all).max()
    im = a.imshow(F, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
    a.axhline(t[-1], color="k", ls="--", lw=1)
    a.set(xlabel="x", ylabel="t", title=title)
    fig.colorbar(im, ax=a)
labels = list(data)
w = 0.2
for i, (form, term) in enumerate([(f, n) for f in libraries for n in truth]):
    errs = [results[form, lab][1][list(truth).index(term)] for lab in labels]
    ax[3].bar(np.arange(3) + (i - 1.5) * w, np.maximum(errs, 1e-9), w, label=f"{form}: {term}")
ax[3].set(yscale="log", xticks=range(3), xticklabels=labels, ylabel="relative coefficient error",
          title="coefficient error (1 = term missed)")
ax[3].legend(fontsize=8)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "06_burgers_pde.png")
fig.savefig(out, dpi=110)
print(f"figure: {out}")

# ---- acceptance (loose, honest) ----
for label in data:                               # weak form: exact support, 2 % coefficients
    ok, errs, _ = results["weak", label]
    assert ok and max(errs) < 0.02, (label, results["weak", label])
ok, errs, _ = results["strong", "clean"]         # strong form: exact on clean data only
assert ok and max(errs) < 0.05, results["strong", "clean"]
assert mol.status == 0 and rel[-1] < 0.05
print("06_burgers_pde OK")
