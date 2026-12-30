"""M8d follow-up: size of cross-platform differences against the frozen seed-0 data.
write FIX.npz (reference host) | check FIX.npz"""
import sys, importlib.util, numpy as np
sys.path[:0] = ["src", "sindy-bench"]
from sindy_bench import systems, refscale
sp = importlib.util.spec_from_file_location("rh", "sindy-bench/tools/registry_hashes.py"); rh = importlib.util.module_from_spec(sp); sp.loader.exec_module(rh)
FAST = ("oscillator", "henon", "forced_oscillator", "pendulum", "hopf_mu")
def note(t, m): print(f"::notice title={t}::{m}")
mode, path = sys.argv[1], sys.argv[2]
if mode == "write":
    np.savez_compressed(path, **{f"{n}/{k}": v for n in FAST for k, v in systems.generate(n, 0).items() if isinstance(v, np.ndarray)})
    sys.exit()
fx = np.load(path)
for n in FAST:
    g = systems.generate(n, 0); worst = (0.0, 0.0, "")
    for k, v in g.items():
        if not isinstance(v, np.ndarray): continue
        r = fx[f"{n}/{k}"]; d = np.abs(v - r)
        if d.size and d.max() > worst[0]:
            sc = systems.channel_scale(r) if r.ndim >= 2 else np.abs(r).max()
            worst = (float(d.max()), float((d / sc).max()), k)
    extra = ""
    if n == "henon":
        a, b = 1.4, 0.3
        for s in ("train", "valid", "test"):
            x = g[f"x_{s}"]; r = fx[f"henon/x_{s}"]
            fd = [int(np.argmax(np.any(xi != ri, axis=1))) if np.any(xi != ri) else -1 for xi, ri in zip(x, r)]
            res = np.abs(x[:, 1:, 0] - (1 - a * x[:, :-1, 0] * x[:, :-1, 0] + x[:, :-1, 1])).max()
            extra += f" {s}:firstdiff={fd},mapres={res:.1e}"
    note(f"diff {n}", f"max_abs={worst[0]:.3e} max_rel_to_scale={worst[1]:.3e} ({worst[2]}){extra}")
for s, ov in (("oscillator", {}), ("henon", {}), ("oscillator", {"damping": 0.0})):
    got = refscale.compute(s, ov); ref = np.asarray(refscale.load_table()["entries"][refscale.key(s, ov)]["scale"])
    note(f"refscale {s}{ov}", f"rel diff {np.abs(got/ref-1).max():.3e}")
