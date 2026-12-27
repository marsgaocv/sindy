import warnings; warnings.simplefilter("ignore")
import numpy as np
from pysindy.differentiation import FiniteDifference, SmoothedFiniteDifference, SpectralDerivative
from math import factorial
f = lambda t: np.sin(3*t) + 0.5*np.cos(t)
def df(t, d):
    # derivative d of sin(3t)+0.5cos(t)
    return 3**d*np.sin(3*t + d*np.pi/2) + 0.5*np.cos(t + d*np.pi/2)
L = 2.0
def grid(N, kind, seed=0):
    if kind == "uniform": return np.linspace(0, L, N)
    if kind == "stretched": s = np.linspace(0,1,N); return L*(s + 0.3*np.sin(np.pi*s)/np.pi)  # smooth map, h ratio up to ~1.6
    if kind == "jitter":
        r = np.random.default_rng(seed); h = L/(N-1); t = np.linspace(0,L,N); t[1:-1] += r.uniform(-0.3,0.3,N-2)*h; return t
Ns = [17, 33, 65, 129, 257, 513, 1025]
print("FD max abs errors. interior = points not touched by boundary stencils; edge = x_dot[0]; rate = log2(e(N)/e(2N-1))")
for kind in ["uniform", "stretched", "jitter"]:
    for d in [1, 2, 3]:
        for order in [1, 2, 3, 4, 6]:
            try: fd = FiniteDifference(order=order, d=d)
            except ValueError as e: continue
            ei, ee = [], []
            for N in Ns:
                t = grid(N, kind)
                x = f(t)[:, None]
                fd = FiniteDifference(order=order, d=d)
                xd = fd._differentiate(x, t).ravel()
                err = np.abs(xd - df(t, d))
                m = (fd.n_stencil - 1)//2 + 1
                ei.append(np.max(err[m:-m-1])); ee.append(err[0])
            ri = np.log2(ei[-3]/ei[-2]); re = np.log2(ee[-3]/ee[-2])
            print(f"{kind:9s} d={d} order={order} n_st={fd.n_stencil}: int N=65 {ei[2]:.2e} N=513 {ei[5]:.2e} N=1025 {ei[6]:.2e} rate(257->513) {ri:.2f} | edge N=65 {ee[2]:.2e} N=513 {ee[5]:.2e} rate {re:.2f}")
# roundoff floor
print("\nRoundoff floor: uniform grid, N=1025 vs N=8193, d=1,2")
for d in [1,2]:
    for order in [2,4,8]:
        out=[]
        for N in [1025, 8193, 65537]:
            t = np.linspace(0,L,N); fd = FiniteDifference(order=order, d=d)
            xd = fd._differentiate(f(t)[:,None], t).ravel(); out.append(np.nanmax(np.abs(xd-df(t,d))[20:-20]))
        print(f"d={d} order={order}: N=1025 {out[0]:.2e} N=8193 {out[1]:.2e} N=65537 {out[2]:.2e}")
# uniform path (scalar dt) vs nonuniform path on identical uniform grid
print("\nScalar-dt path vs array-t path on same uniform grid (max |diff|)")
for N in [65, 1025]:
    for order in [2,4,8]:
        for d in [1,2]:
            t = np.linspace(0,L,N); dt = t[1]-t[0]
            a = FiniteDifference(order=order,d=d)._differentiate(f(t)[:,None], dt)
            b = FiniteDifference(order=order,d=d)._differentiate(f(t)[:,None], t)
            c = FiniteDifference(order=order,d=d, is_uniform=True)._differentiate(f(t)[:,None], t)
            print(f"N={N} order={order} d={d}: |scalar-array|={np.nanmax(np.abs(a-b)):.1e} |is_uniform-array|={np.nanmax(np.abs(c-b)):.1e}")
# is_uniform=True on non-uniform grid -> silent error
t = grid(257, "stretched")
a = FiniteDifference(is_uniform=True)._differentiate(f(t)[:,None], t).ravel()
print(f"\nis_uniform=True on stretched grid N=257: max err {np.max(np.abs(a-df(t,1))):.2e} (no warning)")
# drop_endpoints
t = np.linspace(0,L,33)
for order in [1,2,3,4]:
    xd = FiniteDifference(order=order, drop_endpoints=True)._differentiate(f(t)[:,None], t).ravel()
    nan = np.where(np.isnan(xd))[0]
    print(f"drop_endpoints order={order}: NaN idx {nan.tolist()}")
# axis handling on 3D data
u = np.random.default_rng(1).standard_normal((20, 30, 2)); xs = np.linspace(0,1,20)
U = np.sin(2*np.pi*xs)[:,None,None]*np.ones((20,30,2))
d0 = FiniteDifference(axis=0)._differentiate(U, xs)
print(f"\naxis=0 on (20,30,2) data: max err interior {np.max(np.abs(d0[1:-1]-2*np.pi*np.cos(2*np.pi*xs)[1:-1,None,None])):.2e}")
# periodic
print("\nPeriodic FD on sin(t) over full period (array t), max abs err all points")
for N in [32, 64, 128, 256]:
    t = np.arange(N)*2*np.pi/N
    row=[]
    for order in [2,4]:
        xd = FiniteDifference(order=order, periodic=True)._differentiate(np.sin(t)[:,None], t).ravel()
        row.append(np.max(np.abs(xd-np.cos(t))))
    print(f"N={N}: order2 {row[0]:.2e} order4 {row[1]:.2e}")
# periodic with nonuniform periodic grid
t = np.arange(64)*2*np.pi/64; t = t + 0.2*np.sin(t)
xd = FiniteDifference(order=2, periodic=True)._differentiate(np.sin(t)[:,None], t).ravel()
e = np.abs(xd-np.cos(t)); print(f"periodic, nonuniform periodic grid N=64: interior {e[1:-1].max():.2e} endpoints {e[0]:.2e},{e[-1]:.2e}")
