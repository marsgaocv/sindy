"""M8d follow-up: locate the first operation where this host differs from the reference host.
Usage: python ci_numerics_diag2.py write REF.json   (reference host)  |  check REF.json"""
import sys, json, math, ctypes, glob, platform, numpy as np
sys.path[:0] = ["src", "sindy-bench"]
from sindy_bench import systems

def henon_trace(n=3000):
    p = systems.REGISTRY["henon"].defaults; a, b = p["a"], p["b"]
    z = systems._ic_rng(0, "train", 0).uniform(-0.1, 0.1, size=2); out = []
    for _ in range(n):
        sq = z[0] ** 2; t1 = a * sq; t2 = 1.0 - t1; z = np.array([t2 + z[1], b * z[0]])
        out.append([float(sq).hex(), float(t1).hex(), float(t2).hex(), float(z[0]).hex(), float(z[1]).hex()])
    return out

def grid():
    return np.random.default_rng(0).uniform(-30, 30, 20000)

def funcs():
    x = grid(); r = {}
    for n, f in (("np.sin", np.sin), ("np.cos", np.cos), ("np.exp", lambda v: np.exp(v / 10)), ("np.sqrt", np.sqrt)):
        r[n] = [float(v).hex() for v in f(np.abs(x) if n == "np.sqrt" else x)]
    r["math.sin"] = [float(math.sin(v)).hex() for v in x]
    r["np.float64**2"] = [float(np.float64(v) ** 2).hex() for v in x]
    r["math.pow1.5"] = [float(math.pow(abs(v), 1.5)).hex() for v in x]
    return r, x

def corename():
    for lib in glob.glob(np.__file__.rsplit("/", 1)[0] + "/../scipy_openblas64*/lib/*.so*") + glob.glob(np.__file__.rsplit("/", 2)[0] + "/numpy.libs/*openblas*"):
        try:
            L = ctypes.CDLL(lib)
            for fn in ("scipy_openblas_get_corename64_", "openblas_get_corename64_", "openblas_get_corename"):
                if hasattr(L, fn):
                    g = getattr(L, fn); g.restype = ctypes.c_char_p; return g().decode()
        except OSError:
            pass
    return "?"

def note(title, msg): print(f"::notice title={title}::{msg}")

if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    H = henon_trace(); F, x = funcs()
    if mode == "write":
        json.dump({"henon": H, "funcs": F}, open(path, "w")); print("written"); sys.exit()
    ref = json.load(open(path))
    note("host", f"{platform.libc_ver()} blas_core={corename()}")
    names = ["sq=z0**2", "a*sq", "1-a*sq", "z0", "z1"]
    first = next((i for i in range(len(H)) if H[i] != ref["henon"][i]), None)
    if first is None:
        note("henon", "trace identical for 3000 steps")
    else:
        j = next(k for k in range(5) if H[first][k] != ref["henon"][first][k])
        prev = H[first - 1] if first else None
        note("henon", f"first diff step {first} op {names[j]}: here {H[first][j]} ref {ref['henon'][first][j]}; inputs z0(prev)={prev[3] if prev else 'ic'}")
    for n, vals in F.items():
        bad = [i for i, (u, v) in enumerate(zip(vals, ref["funcs"][n])) if u != v]
        ex = f" e.g. x={x[bad[0]]!r} here {vals[bad[0]]} ref {ref['funcs'][n][bad[0]]}" if bad else ""
        note(f"func {n}", f"{len(bad)} of {len(vals)} differ{ex}")
