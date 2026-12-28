"""M8a attempt A5 bitwise self-check: candidate src/sindy vs the reference package code.

The reference package is extracted from git (default ref checkpoint/m7-frozen, whose src/sindy
equals the A5 parent) into a temporary directory and imported as `sindy_ref`; the candidate is
the working-tree `src/sindy` imported as `sindy`. Every comparison requires identical shape,
dtype, memory layout (C/F contiguity) and bytes (NaN payloads and signed zeros included), or the
identical exception type and message. Seeds are < 10000.

    OMP_NUM_THREADS=1 python research/m8a/A5_selfcheck.py [--ref REF] [--out FILE]
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
import tempfile
import warnings
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_packages(ref):
    tmp = Path(tempfile.mkdtemp(prefix="a5_ref_"))
    data = subprocess.run(["git", "-C", str(ROOT), "archive", ref, "src/sindy"],
                          capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(tmp)
    (tmp / "src" / "sindy").rename(tmp / "sindy_ref")
    sys.path.insert(0, str(tmp))
    sys.path.insert(0, str(ROOT / "src"))
    import sindy
    import sindy_ref
    assert Path(sindy.__file__).resolve().parent == (ROOT / "src" / "sindy").resolve()
    return sindy, sindy_ref


class Checker:
    def __init__(self):
        self.n = 0
        self.fail = []
        self.by_group = {}

    def same(self, group, label, a, b):
        self.n += 1
        self.by_group[group] = self.by_group.get(group, 0) + 1
        ok = self._eq(a, b)
        if not ok:
            self.fail.append(f"{group}: {label}")
        return ok

    def _eq(self, a, b):
        if isinstance(a, Exception) or isinstance(b, Exception):
            return type(a) is type(b) and str(a) == str(b)
        if isinstance(a, (list, tuple)):
            return isinstance(b, (list, tuple)) and len(a) == len(b) and \
                all(self._eq(u, v) for u, v in zip(a, b))
        if isinstance(a, np.ndarray):
            return (isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype
                    and a.flags.c_contiguous == b.flags.c_contiguous
                    and a.flags.f_contiguous == b.flags.f_contiguous
                    and a.tobytes() == b.tobytes())
        return type(a) is type(b) and a == b

    def call(self, group, label, fa, fb):
        out = []
        for f in (fa, fb):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out.append(f())
            except Exception as exc:  # compared by type and message
                out.append(exc)
        return self.same(group, label, *out)


def states(rng, n, d, kind):
    x = rng.standard_normal((n, d))
    if kind == 1:
        x *= 10.0 ** rng.integers(-150, 150, size=(1, d))
    elif kind == 2:                       # special values: signed zeros, inf, nan, subnormals
        flat = x.ravel()
        k = max(1, flat.size // 8)
        idx = rng.choice(flat.size, size=min(flat.size, 5 * k), replace=False)
        vals = [0.0, -0.0, np.inf, -np.inf, np.nan, 5e-324, -1e-310, 1e300]
        flat[idx] = rng.choice(vals, size=idx.size)
    elif kind == 3:
        x = np.asfortranarray(x)         # non C-contiguous input
    elif kind == 4:
        x = rng.integers(-3, 4, size=(n, d)).astype(np.float64)
    return x


def check_libraries(c, S, R):
    g = "polynomial"
    for seed in range(0, 1200):
        rng = np.random.default_rng(seed)
        d = int(rng.choice([1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48]))
        deg = int(rng.integers(0, 6))
        bias, io_, inter = (bool(v) for v in rng.integers(0, 2, 3))
        kw = dict(degree=deg, include_bias=bias, interaction_only=io_ and inter,
                  include_interaction=inter)
        if deg == 0 and not bias:
            bias = kw["include_bias"] = True
        p = R.Polynomial(**kw).n_terms(d)
        if p > 25000:
            continue
        n = int(max(1, min(300, 400000 // max(p, 1))))
        x = states(rng, n, d, int(rng.integers(0, 5)))
        ls, lr = S.Polynomial(**kw), R.Polynomial(**kw)
        lab = f"seed={seed} d={d} {kw} n={n}"
        c.call(g, lab + " transform", lambda: ls.transform(x), lambda: lr.transform(x))
        c.call(g, lab + " exponents", lambda: ls.exponents(d), lambda: lr.exponents(d))
        c.call(g, lab + " terms", lambda: ls.terms(d), lambda: lr.terms(d))
        names = [f"x{i}" for i in range(d)]
        c.call(g, lab + " names", lambda: ls.names(names), lambda: lr.names(names))
        cols = rng.integers(0, p, size=int(rng.integers(0, min(p, 40) + 1)))
        c.call(g, lab + " columns", lambda: ls.transform(x, cols), lambda: lr.transform(x, cols))
        c.call(g, lab + " columns-sorted-unique", lambda: ls.transform(x, np.unique(cols)),
               lambda: lr.transform(x, np.unique(cols)))
        c.call(g, lab + " bad column", lambda: ls.transform(x, [p]), lambda: lr.transform(x, [p]))
        c.call(g, lab + " 1-D input", lambda: ls.transform(x[:, 0]), lambda: lr.transform(x[:, 0]))
        c.call(g, lab + " poly_exponents",
               lambda: S.libraries.poly_exponents(d, deg, bias, kw["interaction_only"], inter),
               lambda: R.libraries.poly_exponents(d, deg, bias, kw["interaction_only"], inter))
    # direct eval_monomials on arbitrary exponent rows (any order, repeats, zero rows)
    for seed in range(1200, 1500):
        rng = np.random.default_rng(seed)
        d = int(rng.integers(1, 10))
        e = rng.integers(0, 7, size=(int(rng.integers(0, 30)), d)) * (rng.random((1, d)) < 0.8)
        x = states(rng, int(rng.integers(1, 200)), d, int(rng.integers(0, 3)))
        c.call("eval_monomials", f"seed={seed}", lambda: S.libraries.eval_monomials(x, e),
               lambda: R.libraries.eval_monomials(x, e))
    # poly_exponents across the whole parameter grid (including degree 0 without bias)
    for d, deg, bias, io_, inter in product(range(1, 9), range(0, 6), (True, False),
                                           (True, False), (True, False)):
        c.call("poly_exponents", f"{d} {deg} {bias} {io_} {inter}",
               lambda: S.libraries.poly_exponents(d, deg, bias, io_, inter),
               lambda: R.libraries.poly_exponents(d, deg, bias, io_, inter))
        c.call("n_poly_terms", f"{d} {deg} {bias} {io_} {inter}",
               lambda: S.libraries.n_poly_terms(d, deg, bias, io_, inter),
               lambda: R.libraries.n_poly_terms(d, deg, bias, io_, inter))

    def composites(P):
        f = [np.sin, lambda a, b: a * b, lambda a: a ** 2 + 1.0]
        return [
            P.Fourier(3),
            P.Fourier(2, include_cos=False),
            P.Custom(f, interaction_only=False, include_bias=True),
            P.Custom(f),
            P.Polynomial(2) + P.Fourier(1),
            P.Polynomial(3, include_bias=False) * P.Fourier(1),
            P.Polynomial(1) * P.Polynomial(2, include_bias=False) * P.Fourier(1, include_sin=False),
            P.Polynomial(4).on([0, 1]) + P.Fourier(2).on([1]),
            P.parameterized(P.Polynomial(3), P.Polynomial(2), 2, 1),
            P.parameterized(P.Polynomial(2) + P.Fourier(1), P.Polynomial(1, include_bias=False), 2, 1),
            P.compat.pysindy.GeneralizedLibrary(
                [P.compat.pysindy.PolynomialLibrary(degree=3), P.compat.pysindy.FourierLibrary()],
                tensor_array=[[1, 1]], inputs_per_library=[[0, 1], [1, 2]]).native
            if hasattr(P.compat.pysindy.GeneralizedLibrary, "native") else P.Polynomial(5),
        ]
    import sindy.compat.pysindy  # noqa: F401  (make S.compat / R.compat available)
    import sindy_ref.compat.pysindy  # noqa: F401
    for seed in range(1500, 1800):
        rng = np.random.default_rng(seed)
        k = seed % 11
        ls, lr = composites(S)[k], composites(R)[k]
        x = states(rng, int(rng.integers(1, 120)), 3, int(rng.integers(0, 5)))
        p = lr.n_terms(3)
        cols = rng.integers(0, p, size=int(rng.integers(0, min(p, 30) + 1)))
        c.call("composite", f"seed={seed} k={k}", lambda: ls.transform(x), lambda: lr.transform(x))
        c.call("composite", f"seed={seed} k={k} columns", lambda: ls.transform(x, cols),
               lambda: lr.transform(x, cols))
        names = ["a", "b", "c"]
        c.call("composite", f"seed={seed} k={k} names", lambda: ls.names(names),
               lambda: lr.names(names))
    # compat GeneralizedLibrary fit_transform (pysindy-style wrapper)
    for seed in range(1800, 1860):
        rng = np.random.default_rng(seed)
        x = states(rng, 50, 3, int(rng.integers(0, 5)))

        def gen(P):
            ps = P.compat.pysindy
            lib = ps.GeneralizedLibrary([ps.PolynomialLibrary(degree=int(seed % 4) + 2),
                                         ps.FourierLibrary(n_frequencies=2)],
                                        tensor_array=[[1, 1]],
                                        inputs_per_library=[[0, 1, 2], [0, 2]])
            return lib.fit_transform(x)
        c.call("generalized", f"seed={seed}", lambda: np.asarray(gen(S)), lambda: np.asarray(gen(R)))


def check_differentiation(c, S, R):
    g = "finite_difference"
    combos = [(o, d) for d in (1, 2, 3, 4) for o in range(1, 7) if not (d % 2 == 0 and o % 2 == 1)]
    for seed in range(2000, 3400):
        rng = np.random.default_rng(seed)
        order, d = combos[seed % len(combos)]
        boundary = ("one_sided", "drop")[(seed // len(combos)) % 2]
        n = int(rng.integers(max(1, d + order - 2), 80))
        D = int(rng.integers(1, 6))
        x = states(rng, n, D, int(rng.integers(0, 5)))
        mode = seed % 4
        h = float(10.0 ** rng.uniform(-4, 1))
        if mode == 0:
            samp = dict(dt=h)
        elif mode == 1:
            samp = dict(t=h * np.arange(n) + rng.uniform(-5, 5))
        elif mode == 2:
            samp = dict(t=np.cumsum(rng.uniform(0.1, 2.0, n)) * h)
        else:
            samp = dict(dt=np.cumsum(rng.uniform(0.5, 1.5, n)) * h)  # array passed as dt
        lab = f"seed={seed} order={order} d={d} {boundary} n={n} D={D} mode={mode}"
        c.call(g, lab, lambda: S.differentiation.finite_difference(x, order=order, d=d,
                                                                  boundary=boundary, **samp),
               lambda: R.differentiation.finite_difference(x, order=order, d=d, boundary=boundary,
                                                           **samp))
        dt = samp.get("dt", samp.get("t"))
        c.call("FiniteDifference.apply", lab,
               lambda: S.FiniteDifference(order, d, boundary).apply(x, dt),
               lambda: R.FiniteDifference(order, d, boundary).apply(x, dt))
        if n >= 11 and mode != 2 and d <= 3:
            c.call("SmoothedFiniteDifference.apply", lab,
                   lambda: S.SmoothedFiniteDifference(order, d, boundary).apply(x, dt),
                   lambda: R.SmoothedFiniteDifference(order, d, boundary).apply(x, dt))
    # repeated calls with changing dt hit the cached integer-offset weights
    rng = np.random.default_rng(3500)
    x = rng.standard_normal((40, 2))
    for rep in range(3):
        for h in (1e-3, 0.5, 7.0, 1e-3):
            c.call("weights-cache", f"rep={rep} h={h}",
                   lambda: S.differentiation.finite_difference(x, h, 4, 2),
                   lambda: R.differentiation.finite_difference(x, h, 4, 2))
    c.call("weights-cache", "fornberg_weights",
           lambda: S.differentiation.fornberg_weights(np.arange(5) - 2, 2),
           lambda: R.differentiation.fornberg_weights(np.arange(5) - 2, 2))


def check_models(c, S, R):
    """End-to-end fits on single and multi-trajectory lists (uniform, t arrays, irregular)."""
    for seed in range(4000, 4120):
        rng = np.random.default_rng(seed)
        D = int(rng.integers(1, 5))
        deg = int(rng.integers(1, 6))
        ntraj = int(rng.integers(1, 4))
        xs = [np.cumsum(rng.standard_normal((int(rng.integers(30, 120)), D)) * 0.1, axis=0)
              for _ in range(ntraj)]
        mode = seed % 3
        if mode == 0:
            kw = dict(dt=0.01)
        elif mode == 1:
            kw = dict(t=[0.01 * np.arange(len(v)) for v in xs])
        else:
            kw = dict(t=[np.cumsum(rng.uniform(0.005, 0.02, len(v))) for v in xs])
        smooth = seed % 2 == 0 and mode != 2

        def fit(P):
            diff = P.SmoothedFiniteDifference(order=2) if smooth else P.FiniteDifference(order=4)
            m = P.SINDy(P.Polynomial(deg), P.STLSQ(threshold=0.05, alpha=0.01), diff)
            m.fit(xs if ntraj > 1 else xs[0], **{k: (v if ntraj > 1 or k == "dt" else v[0])
                                                 for k, v in kw.items()})
            return [m.coefficients, m.predict_derivative(xs[0])]
        c.call("model-fit", f"seed={seed} D={D} deg={deg} ntraj={ntraj} mode={mode} smooth={smooth}",
               lambda: fit(S), lambda: fit(R))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="checkpoint/m7-frozen")
    ap.add_argument("--out", default=str(ROOT / "results/m8a/A5/selfcheck.txt"))
    a = ap.parse_args()
    S, R = load_packages(a.ref)
    c = Checker()
    check_libraries(c, S, R)
    check_differentiation(c, S, R)
    check_models(c, S, R)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src/sindy"],
                           capture_output=True, text=True).stdout.strip()
    lines = [f"A5 bitwise self-check: candidate {ROOT / 'src/sindy'} (HEAD {head}"
             f"{', src dirty' if dirty else ''}) vs reference {a.ref}",
             f"numpy {np.__version__}; seeds 0..4119 (< 10000)",
             f"comparisons: {c.n}; failures: {len(c.fail)}"]
    lines += [f"  {k}: {v}" for k, v in sorted(c.by_group.items())]
    lines += ["FAILURES:"] + c.fail[:200] if c.fail else ["RESULT: PASS (all comparisons bitwise identical)"]
    text = "\n".join(lines) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)
    return 1 if c.fail else 0


if __name__ == "__main__":
    sys.exit(main())
