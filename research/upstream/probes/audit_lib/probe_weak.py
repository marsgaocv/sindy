import warnings; warnings.simplefilter("ignore")
import numpy as np, time
from scipy.special import gamma
from scipy.integrate import quad
from pysindy.feature_library import WeakPDELibrary, PolynomialLibrary
def phi_int(p): return np.sqrt(np.pi)*gamma(p+1)/gamma(p+1.5)  # int_{-1}^{1} (1-x^2)^p
f = lambda t: np.sin(3*t) + 0.5*np.cos(t)
df = lambda t: 3*np.cos(3*t) - 0.5*np.sin(t)
print("1D weak: sum(fullweights0[k]) vs H_k*int phi (exact for piecewise-linear quadrature) and sum(fulltweights) vs 0")
for p in [2, 4, 8, 16, 32]:
    row=[]
    for N in [101, 1001, 10001, 100001]:
        np.random.seed(0)
        t = np.linspace(0, 2, N)
        w = WeakPDELibrary(spatiotemporal_grid=t, K=20, p=p, H_xt=0.2)
        rel0=[]; s1=[]
        for k in range(w.K):
            tk = t[w.inds_k[k][0]]; H = (tk[-1]-tk[0])/2
            rel0.append(abs(w.fullweights0[k].sum() - H*phi_int(p))/(H*phi_int(p)))
            s1.append(abs(w.fulltweights[k].sum()))
        row.append(f"N={N}: rel|sum w0 - exact| {max(rel0):.1e}, |sum wt| {max(s1):.1e}")
    print(f" p={p}: " + "; ".join(row))
print("\n1D weak target -int u phi' (convert_u_dot_integral) vs int u' phi (adaptive quad), p=4, H_xt=0.2, K=20")
for N in [51, 101, 201, 401, 801, 1601, 3201]:
    np.random.seed(0); t = np.linspace(0, 2, N)
    w = WeakPDELibrary(function_library=PolynomialLibrary(degree=1, include_bias=False), spatiotemporal_grid=t, K=20, p=4, H_xt=0.2)
    u = f(t)[:,None]
    tgt = w.convert_u_dot_integral(u).ravel()
    w.fit(u); feat = w.transform(u)[:,0]
    errs=[]; errf=[]
    for k in range(w.K):
        tk = t[w.inds_k[k][0]]; a, b = tk[0], tk[-1]; c=(a+b)/2; H=(b-a)/2
        phi = lambda s: (1-((s-c)/H)**2)**4
        ex = quad(lambda s: df(s)*phi(s), a, b, epsabs=1e-14, epsrel=1e-13)[0]
        exf = quad(lambda s: f(s)*phi(s), a, b, epsabs=1e-14, epsrel=1e-13)[0]
        errs.append(abs(tgt[k]-ex)); errf.append(abs(feat[k]-exf))
    print(f" N={N}: max|target err| {max(errs):.2e}; max|feature int u phi err| {max(errf):.2e}")
print("\n2D weak (x,t): u = sin(2x) cos(t). Compare weak features to tensor Gauss quadrature of strong form")
def gl(a,b,n=60):
    xg, wg = np.polynomial.legendre.leggauss(n); return (b-a)/2*xg+(a+b)/2, (b-a)/2*wg
for Nx in [33, 65, 129, 257]:
    np.random.seed(1)
    xs = np.linspace(0, np.pi, Nx); ts = np.linspace(0, 2, Nx)
    X, T = np.meshgrid(xs, ts, indexing="ij"); G = np.stack([X, T], -1)
    u = (np.sin(2*X)*np.cos(T))[..., None]
    w = WeakPDELibrary(function_library=PolynomialLibrary(degree=2, include_bias=False), derivative_order=2, spatiotemporal_grid=G, K=10, p=4, H_xt=[0.3,0.3], include_interaction=True)
    w.fit(u); F = w.transform(u); names = w.get_feature_names(); tgt = w.convert_u_dot_integral(u).ravel()
    iu = names.index("x0"); ixx = names.index("x0_11"); imix = names.index("x0x0_1")
    e = {"u_t":[], "u":[], "u_xx":[], "u u_x":[]}
    for k in range(w.K):
        xk = xs[w.inds_k[k][0]]; tk = ts[w.inds_k[k][1]]
        cx, Hx = (xk[0]+xk[-1])/2, (xk[-1]-xk[0])/2; ct, Ht = (tk[0]+tk[-1])/2, (tk[-1]-tk[0])/2
        xg, wx = gl(xk[0], xk[-1]); tg, wt = gl(tk[0], tk[-1])
        XX, TT = np.meshgrid(xg, tg, indexing="ij"); W = wx[:,None]*wt[None,:]
        PHI = (1-((XX-cx)/Hx)**2)**4 * (1-((TT-ct)/Ht)**2)**4
        U = np.sin(2*XX)*np.cos(TT); Ut = -np.sin(2*XX)*np.sin(TT); Uxx = -4*U; Ux = 2*np.cos(2*XX)*np.cos(TT)
        for key, val, ex in [("u_t", tgt[k], Ut), ("u", F[k,iu], U), ("u_xx", F[k,ixx], Uxx), ("u u_x", F[k,imix], U*Ux)]:
            exv = np.sum(W*PHI*ex); e[key].append(abs(val-exv)/max(abs(exv),1e-3))
    print(f" Nx=Nt={Nx}: max rel err " + ", ".join(f"{k} {max(v):.1e}" for k,v in e.items()))
print("\nNames (2D, order 2, degree 2):", names)
