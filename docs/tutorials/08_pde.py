"""Tutorial 08: a 1-D PDE, strong and weak form (advection-diffusion, analytic solution).

Run: PYTHONPATH=src python docs/tutorials/08_pde.py

    u_t = -c u_x + nu u_xx  on a periodic domain [0, 2 pi),  c = 0.5, nu = 0.1,

with the exact solution u = sum_k a_k exp(-nu k^2 t) sin(k (x - c t) + phi_k). A field is an
array (T, *space, D) declared by `grid=sindy.Grid(...)`. The strong form differentiates the
field pointwise; the weak form integrates against compact test functions and is far less
sensitive to noise. A larger example (Burgers): examples/pde_burgers.py; guide: docs/pde.md.
"""
import numpy as np

import sindy

C, NU = 0.5, 0.1
nx, nt, dt = 128, 101, 0.02
x = 2 * np.pi * np.arange(nx) / nx
t = dt * np.arange(nt)
modes = [(1, 1.0, 0.0), (2, 0.5, 0.3), (3, 0.3, 1.1)]           # (k, a_k, phi_k)
T, Xg = np.meshgrid(t, x, indexing="ij")
u = sum(a * np.exp(-NU * k * k * T) * np.sin(k * (Xg - C * T) + ph) for k, a, ph in modes)
u = u[..., None]                                                 # (T, X, 1): one channel

grid = sindy.Grid(x, periodic=True)
funcs = sindy.Polynomial(2, include_bias=False)
opt = sindy.STLSQ(threshold=0.05, alpha=1e-5)

# 1. Strong form, spectral spatial derivatives, clean data.
strong_lib = sindy.PDELibrary(funcs, derivative_order=2, method="spectral")
strong = sindy.fit(u, dt, grid=grid, library=strong_lib, optimizer=opt,
                   differentiation=sindy.FiniteDifference(order=4))
print("strong, clean:    u' =", strong.equations(precision=4)[0])

# 2. Strong and weak form on 5 % noise.
rng = np.random.default_rng(0)
noisy = u + 0.05 * u.std() * rng.standard_normal(u.shape)
strong_n = sindy.fit(noisy, dt, grid=grid, library=strong_lib, optimizer=opt)
weak_lib = sindy.WeakPDELibrary(funcs, derivative_order=2, n_windows=100, window=(31, 41),
                                p=4, seed=0)
weak_n = sindy.fit(noisy, dt, grid=grid, library=weak_lib, optimizer=opt)
print("strong, 5% noise: u' =", strong_n.equations(precision=4)[0])
print("weak,   5% noise: u' =", weak_n.equations(precision=4)[0])

# 3. Field-shaped right-hand side of the weak model: model(u) evaluates u_t on the field.
u_t = weak_n(u)
print("weak_n(u) shape:", u_t.shape)


# 4. Checks: exact support and accurate coefficients where claimed.
def coefs(m):
    return {n: v for n, v in zip(m.term_names, m.coefficients()[:, 0]) if v != 0}


cs, cw = coefs(strong), coefs(weak_n)
assert set(cs) == {"u_x", "u_xx"} and set(cw) == {"u_x", "u_xx"}, (cs, cw)
assert abs(cs["u_x"] + C) < 1e-4 and abs(cs["u_xx"] - NU) < 1e-4, cs
assert abs(cw["u_x"] + C) < 0.02 and abs(cw["u_xx"] - NU) < 0.01, cw
assert set(coefs(strong_n)) != {"u_x", "u_xx"}   # pointwise derivatives amplify the noise
assert u_t.shape == u.shape
print("08_pde: all checks passed")
