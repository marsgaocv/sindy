"""Re-review (post a0d66c9): M-3 load behaviour and M-2 simulate edge cases with the new guards.
Each simulate case runs in a subprocess with a timeout so a hang is reported, not suffered."""
import sys, json, os, tempfile, subprocess, textwrap
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
import sindy

t = np.arange(0, 5, 0.01)
X = np.column_stack([np.cos(t), -np.sin(t)])
d = tempfile.mkdtemp()
sfd = sindy.SmoothedFiniteDifference(smoother=lambda x: x)
m = sindy.SINDy(differentiation=sfd).fit(X, dt=0.01)
p = sindy.save(m, os.path.join(d, "a.json"))
for label, call in (("custom smoother, no differentiation=", lambda: sindy.load(p)),
                    ("custom smoother, differentiation=sfd", lambda: sindy.load(p, differentiation=sfd))):
    try:
        r = call(); print(f"[M-3] {label}: loaded, differentiation={r.differentiation.params()}")
    except Exception as e:
        print(f"[M-3] {label}: {type(e).__name__}: {str(e)[:90]}")
doc = json.loads(p.read_text())
bad = dict(doc, differentiation={"type": "spectral"})
try:
    sindy.io.from_dict(bad); print("[M-3] unknown type: loaded (BAD)")
except ValueError as e:
    print("[M-3] unknown type: ValueError")
m0 = sindy.SINDy().fit(X, dt=0.01); doc0 = sindy.io.to_dict(m0)
doc0["coefficients"] = doc0["coefficients"][:-1]
try:
    sindy.io.from_dict(doc0); print("[M-3] truncated coefficients: loaded (BAD)")
except ValueError as e:
    print("[M-3] truncated coefficients: ValueError:", str(e)[:80])

CASES = {
    "log(x) x0=-1 (rhs(x0) NaN)": ("lambda t, x: np.log(x)", "[-1.0]", "np.linspace(0, 1, 11)"),
    "1/x x0=0 (rhs(x0) inf)": ("lambda t, x: 1.0 / x", "[0.0]", "np.linspace(0, 1, 11)"),
    "-sqrt(x) through 0": ("lambda t, x: -np.sqrt(x)", "[1.0]", "np.linspace(0, 4, 41)"),
    "x^2 blow-up": ("lambda t, x: x ** 2", "[1.0]", "np.linspace(0, 2, 21)"),
}
for name, (rhs, x0, tt) in CASES.items():
    for method in ("LSODA", "RK45", "RK23", "DOP853", "Radau", "BDF", "rk4"):
        code = textwrap.dedent(f"""
            import sys, warnings; sys.path.insert(0, "/home/mars/sindy/src"); warnings.filterwarnings("ignore")
            import numpy as np
            from sindy.simulate import simulate
            f = simulate({rhs}, {x0}, {tt}, method="{method}", max_steps=100000)
            s = f.status
            print(f"ok={{s.ok}} n_valid={{s.n_valid}} t_last_valid={{s.t_last_valid:.4g}} msg={{s.message[:70]!r}}")
        """)
        try:
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
            res = out.stdout.strip() or ("EXC " + out.stderr.strip().splitlines()[-1][:100])
        except subprocess.TimeoutExpired:
            res = "TIMEOUT (>20 s)"
        print(f"[M-2] {name:28s} {method:6s} {res}")
try:
    sindy.simulate(lambda t, x: -x, [1e11], np.linspace(0, 1, 5)); print("[M-2] x0=1e11: accepted")
except ValueError as e:
    print("[M-2] x0=1e11:", e)
