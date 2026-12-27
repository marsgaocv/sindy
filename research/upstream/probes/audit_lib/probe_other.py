import warnings; warnings.simplefilter("ignore")
import numpy as np, time
from pysindy.differentiation import *
f = lambda t: np.sin(3*t) + 0.5*np.cos(t)
df = lambda t: 3*np.cos(3*t) - 0.5*np.sin(t)
print("SmoothedFiniteDifference (savgol window 11, poly 3) on clean signal, t in [0,2]")
for N in [33, 65, 129, 257, 513, 1025]:
    t = np.linspace(0,2,N); x = f(t)[:,None]
    e = np.abs(SmoothedFiniteDifference()._differentiate(x, t).ravel() - df(t))
    print(f" N={N}: interior max {e[6:-6].max():.2e} edge {e[0]:.2e}")
print("Noisy (sigma=0.01) N=513, rmse interior:")
r = np.random.default_rng(0); t = np.linspace(0,2,513); xn = f(t)[:,None] + 0.01*r.standard_normal((513,1))
for name, m in [("FD2", FiniteDifference()), ("SFD w11", SmoothedFiniteDifference()), ("SFD w31", SmoothedFiniteDifference(smoother_kws={"window_length":31,"polyorder":3}))]:
    e = m._differentiate(xn, t).ravel() - df(t); print(f" {name}: rmse {np.sqrt(np.mean(e[20:-20]**2)):.3e}")
print("\nSpectralDerivative d=1 (periodic sin(2 pi k t) on [0,1) vs non-periodic f on [0,2])")
for N in [16, 32, 64, 128]:
    tp = np.arange(N)/N; xp = np.sin(2*np.pi*3*tp)[:,None]
    ep = np.max(np.abs(SpectralDerivative()._differentiate(xp, tp).ravel() - 6*np.pi*np.cos(2*np.pi*3*tp)))
    t = np.linspace(0,2,N); en = np.abs(SpectralDerivative()._differentiate(f(t)[:,None], t).ravel()-df(t))
    print(f" N={N}: periodic max err {ep:.2e}; nonperiodic max {en.max():.2e} middle {en[N//2]:.2e}")
tp = np.arange(64)/64; xp = np.sin(2*np.pi*3*tp)[:,None]
e2 = np.max(np.abs(SpectralDerivative(d=2)._differentiate(xp, tp).ravel() + (6*np.pi)**2*np.sin(2*np.pi*3*tp)))
print(f" d=2 periodic N=64 max err {e2:.2e}")
# axis
U = np.sin(2*np.pi*np.arange(32)/32)[:,None,None]*np.ones((32,5,1))
d = SpectralDerivative(axis=0)._differentiate(U, np.arange(32)/32)
print(f" axis=0 on (32,5,1): max err {np.max(np.abs(d - 2*np.pi*np.cos(2*np.pi*np.arange(32)/32)[:,None,None])):.2e}")
print("\nSINDyDerivative kinds (N=257, t in [0,2]), clean and noisy(0.01)")
t = np.linspace(0,2,257); x = f(t)[:,None]; xn = x + 0.01*np.random.default_rng(1).standard_normal(x.shape)
for kw in [dict(kind="finite_difference", k=1), dict(kind="savitzky_golay", left=0.05, right=0.05, order=3), dict(kind="spline", s=1e-2), dict(kind="trend_filtered", order=0, alpha=1e-2), dict(kind="spectral"), dict(kind="kalman", alpha=1e-4)]:
    try:
        m = SINDyDerivative(**kw)
        t0=time.perf_counter(); a = m._differentiate(x, t).ravel(); el=time.perf_counter()-t0
        b = SINDyDerivative(**kw)._differentiate(xn, t).ravel()
        ea = np.abs(a-df(t)); eb = b-df(t)
        print(f" {kw}: clean interior max {ea[10:-10].max():.2e} edge {ea[0]:.2e}; noisy rmse {np.sqrt(np.mean(eb[10:-10]**2)):.2e}; {el*1e3:.1f} ms")
    except Exception as e:
        print(f" {kw}: EXC {type(e).__name__} {str(e)[:120]}")
import derivative; print(" derivative pkg version", getattr(derivative, "__version__", "?"))
