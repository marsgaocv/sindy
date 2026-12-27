"""Independent check for BUG-0060. Own check: (a) the docstring says p is a 'Positive integer' and the
error text says 'must be > 0', so p=0 should be rejected; (b) for x(t)=exp(-t), the true integral of x'
over any cell [a,b] subset of [0,2] is exp(-a)-exp(-b) > 0 in magnitude, so a correct weak target with
phi==1 cannot be all zero; (c) end-to-end: fit SINDy with the weak library on x'=-x and compare the
recovered coefficient with the analytic -1 for p=0 versus the default p=4."""
import numpy as np, pysindy as ps, warnings
warnings.simplefilter("ignore")
print("numpy", np.__version__, "pysindy", ps.__file__)
t = np.linspace(0, 2, 400); x = np.exp(-t)[:, None]
res = {}
for p in (0, 4):
    np.random.seed(0)
    try:
        lib = ps.WeakPDELibrary(function_library=ps.PolynomialLibrary(degree=1, include_bias=False),
                                spatiotemporal_grid=t, K=50, p=p)
    except ValueError as e:
        print(f"p={p}: rejected ({e})"); res[p] = None; continue
    tgt = np.asarray(lib.convert_u_dot_integral(x)).ravel()
    m = ps.SINDy(feature_library=lib, optimizer=ps.STLSQ(threshold=0.0)).fit(x, t=t)
    c = float(np.ravel(m.coefficients())[0])
    print(f"p={p}: accepted; max|weak target|={np.max(np.abs(tgt)):.3e}; fitted coef={c:.4f} (truth -1)")
    res[p] = (np.max(np.abs(tgt)), c)
H = 2 / 20
print(f"independent lower bound on |int x' over a cell of width 2H*(shrunk)| > 0, e.g. full cell: "
      f"exp(-(2-2H))-exp(-2) = {np.exp(-(2-2*H))-np.exp(-2):.3e}")
ok = res[0] is not None and res[0][0] == 0.0 and abs(res[0][1]) < 0.5 and abs(res[4][1] + 1) < 1e-2
print("VERDICT-CHECK:", "CONFIRMS" if ok else "PARTIAL" if res[0] is not None else "REFUTES")
