"""Second check of BUG-0083 (M6.5c): re-run the M6 review probe p15, written independently of
the registry reproducer (research/upstream/probes/m6_review/p15_wrappedoptimizer_predict.py,
noisy Lorenz, default degree-2 library, 12 optimizer configurations), once against PySINDy
(sindy-ref) and once against this package's compat layer (sindy-replay, PYTHONPATH=src),
and compare. The compat layer predicts with Θ·coef of its final coefficients, so a
configuration whose coefficients agree (<= 1e-8 relative) while the predictions differ
shows that upstream predict is not the reported model.

Run from anywhere: python verify/V-BUG-0083.py   (prints one RESULT line, exits 0)."""
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PROBE = os.path.join(ROOT, "research/upstream/probes/m6_review/p15_wrappedoptimizer_predict.py")
REF = "/home/mars/anaconda3/envs/sindy-ref/bin/python"
REPLAY = "/home/mars/anaconda3/envs/sindy-replay/bin/python"


def run(py, pythonpath, out):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    r = subprocess.run([py, PROBE, out], env=env, cwd=tempfile.gettempdir(),
                       capture_output=True, text=True, timeout=600)
    print(r.stdout.strip(), r.stderr.strip()[-300:])
    return pickle.load(open(out, "rb"))


with tempfile.TemporaryDirectory() as d:
    ref = run(REF, None, os.path.join(d, "ref.pkl"))
    ours = run(REPLAY, os.path.join(ROOT, "src"), os.path.join(d, "ours.pkl"))
shown = 0
for k in [k for k in ref if not k.endswith("_pred")]:
    a, b = ref[k], ours.get(k)
    if isinstance(a, str) or isinstance(b, str) or b is None:
        print(f"{k:24s} ref: {a if isinstance(a, str) else 'ok'} | ours: "
              f"{b if isinstance(b, str) else 'ok'}")
        continue
    dc = float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-300))
    pa, pb = ref[k + "_pred"], ours[k + "_pred"]
    dp = float(np.abs(pa - pb).max())
    flag = dc <= 1e-8 and dp > 1e-6 * max(np.abs(pb).max(), 1.0)
    shown += flag
    print(f"{k:24s} coef rel diff {dc:.2e}  max |predict_ref - predict_ours| {dp:.3g} "
          f"(prediction scale {np.abs(pb).max():.3g}){'  <- predict != coefficients' if flag else ''}")
print(f"{shown} configuration(s) with equal coefficients and different predictions")
print("RESULT: REPRODUCED" if shown else "RESULT: NOT_REPRODUCED")
