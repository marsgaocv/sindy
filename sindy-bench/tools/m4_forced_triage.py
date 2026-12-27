"""S6 adjudication: forced-oscillator forecast mismatches vs an independent DOP853 rtol=atol=1e-13 integration of the candidate model with the same control spline. Usage: python sindy-bench/tools/m4_forced_triage.py system,preset,noise,seed ..."""
import json, sys, glob, numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import make_interp_spline
def art(run, case):
    for d in glob.glob(f"results/runs/{run}/work/*/artifacts"):
        r = glob.glob(d.replace("/artifacts", "") + "/*.json")
        s = json.load(open(d + "/spec.json"))
        yield d, s
for case in sys.argv[1:]:
    sysname, preset, noise, seed = case.split(",")
    outs = {}
    for run in ("R20261227-124129-m4-differential-v1-reference-f27f", "R20261227-123839-m4-differential-v1-candidate-c431"):
        for d in glob.glob(f"results/runs/{run}/work/*"):
            c = json.load(open(d + "/input.a1.json"))["case"] if glob.glob(d + "/input.a1.json") else None
            if c and c["case_id"] == f"{sysname}/discovery/s{seed}/r0/preset={preset}/system.noise={noise}":
                outs[run[-4:]] = np.load(d + "/artifacts/output.npz"); q = np.load(d + "/artifacts/query.npz")
    o = outs["c431"]
    terms = json.loads(str(o["terms_json"])); coef = o["coef"][:, :2]
    tf = q["t_forecast"]
    for j, x0 in enumerate(q["x0"]):
        sp = make_interp_spline(tf, q["u_forecast"][j], k=3)
        def rhs(t, x):
            z = np.r_[x, sp(t)]
            th = np.array([np.prod(z ** np.array(e)) for e in terms])
            return th @ coef
        ref = solve_ivp(rhs, (tf[0], tf[-1]), x0, t_eval=tf, method="DOP853", rtol=1e-13, atol=1e-13).y.T
        for k, v in outs.items():
            print(case, j, k, "max|forecast - DOP853(1e-13)| =", np.nanmax(np.abs(v["forecast"][j] - ref)))
