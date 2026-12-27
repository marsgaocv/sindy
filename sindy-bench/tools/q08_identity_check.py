"""Q-08 additivity check (M4 S2): every sampled case of the existing protocols gets identical prepared
data (spec data_hash, fit/query npz contents, evaluator arrays, truth) with the HEAD evaluator
and with the modified (additive) evaluator. Usage: python q08_identity_check.py REPO OLD_SINDY_BENCH_DIR
(OLD = a copy of sindy-bench/ at the parent commit). Output: results/reports/m4_q08_identity_check.txt."""
import importlib, json, sys, tempfile, glob
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1]); OLD = Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
from harness import runs

def load(path):
    for k in [m for m in sys.modules if m.startswith("sindy_bench")]:
        del sys.modules[k]
    sys.path.insert(0, str(path))
    import sindy_bench.evaluate as ev
    sys.path.pop(0)
    return ev

new = load(ROOT / "sindy-bench"); old = load(OLD)
assert new.__file__ != old.__file__
n = bad = 0
for proto in sorted(glob.glob(str(ROOT / "experiments/*.yaml"))):
    if "q08" in proto or "budget" in proto: continue
    try:
        p = runs.load_protocol(proto); cases = runs.expand_cases(p)
    except Exception as e:
        print("skip", Path(proto).name, e); continue
    from sindy_bench import systems as S  # either copy; registry identical
    seen = 0
    for c in cases[::max(1, len(cases) // 40)]:
        if c["system"] not in S.REGISTRY: continue
        if seen >= 40: break
        seen += 1
        outs = []
        for ev in (old, new):
            d = Path(tempfile.mkdtemp())
            try:
                pr = ev.prepare(c, d)
            except Exception as e:
                outs.append(("error", repr(e))); continue
            arrs = {f: dict(np.load(d / f)) for f in ("fit.npz", "query.npz")}
            outs.append((pr["spec"]["data_hash"], arrs, pr["evaluator"], pr["truth"]))
        n += 1
        a, b = outs
        same = a[0] == b[0] and (a[0] == "error" or (
            all(np.array_equal(a[1][f][k], b[1][f][k]) for f in a[1] for k in a[1][f]) and
            set(a[1]["fit.npz"]) == set(b[1]["fit.npz"]) and
            all(np.array_equal(a[2][k], b[2][k]) for k in a[2]) and a[3] == b[3]))
        if not same:
            bad += 1; print("DIFF", Path(proto).name, c["case_id"])
    print(Path(proto).name, "checked", seen)
print("total", n, "differences", bad)
