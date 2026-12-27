import numpy as np, warnings
from scipy.integrate import solve_ivp
import pysindy as ps

def lorenz(t, z, s=10., r=28., b=8/3):
    return [s*(z[1]-z[0]), z[0]*(r-z[2])-z[1], z[0]*z[1]-b*z[2]]

def lorenz_data(n=5000, dt=0.002, noise=0.0, seed=0):
    t = np.arange(n)*dt
    sol = solve_ivp(lorenz, (t[0], t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12)
    X = sol.y.T
    dX = np.array([lorenz(0, z) for z in X])
    rng = np.random.default_rng(seed)
    dXn = dX + noise*np.std(dX, axis=0)*rng.standard_normal(dX.shape)
    lib = ps.PolynomialLibrary(degree=2).fit(X)
    Theta = lib.transform(X)
    return np.asarray(Theta), dXn, lib.get_feature_names(['x','y','z'])

def true_xi():
    # features: 1 x y z x^2 xy xz y^2 yz z^2
    Xi = np.zeros((3, 10))
    Xi[0, 1], Xi[0, 2] = -10, 10
    Xi[1, 1], Xi[1, 2], Xi[1, 6] = 28, -1, -1
    Xi[2, 3], Xi[2, 5] = -8/3, 1
    return Xi

def np_stlsq(Theta, Y, threshold, alpha, max_iter=20, unbias=True):
    """Independent reimplementation of Brunton et al. 2016 STRidge loop."""
    n, p = Theta.shape
    m = Y.shape[1]
    Xi = np.linalg.lstsq(Theta, Y, rcond=None)[0].T
    ind = np.ones((m, p), bool)
    prev = (Xi != 0)
    for it in range(max_iter):
        new = np.zeros((m, p))
        for i in range(m):
            if not ind[i].any():
                continue
            A = Theta[:, ind[i]]
            c = np.linalg.solve(A.T @ A + alpha*np.eye(A.shape[1]), A.T @ Y[:, i])
            full = np.zeros(p); full[ind[i]] = c
            keep = np.abs(full) >= threshold
            full[~keep] = 0
            new[i] = full; ind[i] = keep
        if np.array_equal(new != 0, prev):
            break
        prev = new != 0
    Xi = new
    if unbias:
        for i in range(m):
            if ind[i].any():
                Xi[i, ind[i]] = np.linalg.lstsq(Theta[:, ind[i]], Y[:, i], rcond=None)[0]
    return Xi, it+1
