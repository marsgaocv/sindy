"""M8a A5 micro-benchmark: python A5_micro.py ROOT (imports ROOT/src/sindy); prints medians in microseconds."""
import sys, time, json, resource
sys.path.insert(0, sys.argv[1] + "/src")
import numpy as np, sindy
rng = np.random.default_rng(7)
X = np.cumsum(rng.standard_normal((5000, 3)), axis=0)
def t(f, n=41):
    for _ in range(3): f()
    ts=[]
    for _ in range(n):
        a=time.perf_counter_ns(); f(); ts.append(time.perf_counter_ns()-a)
    return float(np.median(ts))/1e3
r = {}
for deg in (2, 3, 4, 5):
    r[f"lib_deg{deg}"] = t(lambda: sindy.Polynomial(deg).transform(X))
X12 = rng.standard_normal((2000, 12))
r["lib_D12_deg3"] = t(lambda: sindy.Polynomial(3).transform(X12), 11)
r["fd_order2"] = t(lambda: sindy.FiniteDifference(order=2)(X, 0.002))
r["fd_order4_d2"] = t(lambda: sindy.FiniteDifference(order=4, d=2)(X, 0.002))
tt = np.cumsum(rng.uniform(0.001, 0.003, 5000))
r["fd_order2_irregular"] = t(lambda: sindy.FiniteDifference(order=2)(X, tt))
r["sfd_order2"] = t(lambda: sindy.SmoothedFiniteDifference(order=2)(X, 0.002))
print(json.dumps(r))
