"""Run an upstream PySINDy example script against the reference and against sindy.compat.

    python sindy-bench/tools/legacy_example.py <example-dir-name> --cand-python P --ref-python P

The upstream checkout is never written: the example directory is copied to a temp dir.  The
candidate run puts a one-line bridge package `pysindy` (re-exporting sindy.compat.pysindy) first
on the path, in an interpreter that does not have pysindy installed.  Matplotlib is forced to the
Agg backend.  Output: both stdouts, a unified diff, and the exit codes, as JSON on stdout.
"""
import argparse
import difflib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

UPSTREAM = Path("/home/mars/sindy_upstream/pysindy-v2.1.0/examples")


def run(python, workdir, extra_path=None):
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
    if extra_path:
        env["PYTHONPATH"] = str(extra_path)
    else:
        env.pop("PYTHONPATH", None)
    p = subprocess.run([python, "example.py"], cwd=workdir, env=env, capture_output=True, text=True,
                       timeout=1800)
    return p.returncode, p.stdout, p.stderr[-4000:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("example")
    ap.add_argument("--cand-python", required=True)
    ap.add_argument("--ref-python", required=True)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bridge = tmp / "bridge" / "pysindy"
        bridge.mkdir(parents=True)
        (bridge / "__init__.py").write_text("from sindy.compat.pysindy import *  # noqa\nfrom sindy.compat.pysindy import __getattr__  # noqa\n")
        out = {}
        for who, py, path in (("reference", a.ref_python, None), ("candidate", a.cand_python, tmp / "bridge")):
            wd = tmp / who
            shutil.copytree(UPSTREAM / a.example, wd)
            rc, so, se = run(py, wd, path)
            out[who] = {"rc": rc, "stdout": so, "stderr_tail": se}
        out["identical_stdout"] = out["reference"]["stdout"] == out["candidate"]["stdout"]
        out["diff"] = "".join(difflib.unified_diff(out["reference"]["stdout"].splitlines(True),
                                                   out["candidate"]["stdout"].splitlines(True),
                                                   "reference", "candidate"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
