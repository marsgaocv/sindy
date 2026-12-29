"""PDE tutorial (M5b): recover viscous Burgers u_t = -u u_x + 0.1 u_xx from a gridded field,
with the strong form (pointwise derivatives) and the weak form (integrals against test
functions), on clean and on 5 % noisy data. Needs only numpy and scipy (see docs/pde.md).
"""
import numpy as np
from scipy.integrate import solve_ivp

import sindy

# --- data: pseudo-spectral solution on a periodic grid; field layout (T, X, D) ---------------
nu, L, nx = 0.1, 16.0, 256
x = -L / 2 + L * np.arange(nx) / nx
k = 2 * np.pi * np.fft.rfftfreq(nx, d=L / nx)


def rhs(_t, z):
    uh = z[:k.size] + 1j * z[k.size:]
    u = np.fft.irfft(uh, n=nx)
    d = -np.fft.rfft(u * np.fft.irfft(1j * k * uh, n=nx)) * (k < 2 / 3 * k.max()) - nu * k**2 * uh
    return np.concatenate([d.real, d.imag])


t = np.arange(101) * 0.1
uh0 = np.fft.rfft(np.exp(-x**2))
sol = solve_ivp(rhs, (0, t[-1]), np.concatenate([uh0.real, uh0.imag]), t_eval=t,
                method="DOP853", rtol=1e-10, atol=1e-12)
u = np.fft.irfft(sol.y[:k.size] + 1j * sol.y[k.size:], n=nx, axis=0).T[..., None]  # (101, 256, 1)

# --- the grid declares the spatial axes; periodic boundaries are explicit metadata -----------
grid = sindy.Grid(x, periodic=True)
functions = sindy.Polynomial(2, include_bias=False)
strong = sindy.PDELibrary(functions, derivative_order=3, include_bias=True)
weak = sindy.WeakPDELibrary(functions, derivative_order=3, include_bias=True,
                            n_windows=200, window=(31, 51), p=4, seed=0)
opt = sindy.STLSQ(threshold=0.05, alpha=1e-5)

noisy = u + 0.05 * u.std() * np.random.default_rng(0).standard_normal(u.shape)
for name, lib in (("strong", strong), ("weak", weak)):
    for label, data in (("clean", u), ("5% noise", noisy)):
        m = sindy.fit(data, 0.1, grid=grid, library=lib, optimizer=opt)
        print(f"{name:6s} {label:8s} u' = {m.equations(precision=4)[0]}")

model = sindy.fit(noisy, 0.1, grid=grid, library=weak, optimizer=opt)
u_t = model(u)                                         # grid-shaped field derivative (T, X, 1)
c = dict(zip(model.term_names, model.coefficients()[:, 0]))
assert u_t.shape == u.shape and model.complexity == 2
assert abs(c["u u_x"] + 1) < 0.02 and abs(c["u_xx"] - nu) < 0.005
print(model.summary())
print("PDE EXAMPLE OK")
