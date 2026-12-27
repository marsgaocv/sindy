"""M3 clean-install gate (MASTER_PLAN §4 M3; review M3-M-5), offline and recorded.

1. Build a wheel of this repo (no deps, no build isolation) with the sindy-dev interpreter.
2. Create `venv --without-pip` whose site-packages hold ONLY numpy and scipy (symlinked from
   sindy-dev, so the versions are the locked ones) plus the unpacked wheel.
3. In that venv with `python -I`: import sindy and list loaded third-party top-level modules;
   run examples/quickstart.py; run upstream examples/tutorial_1 through a two-line `pysindy`
   alias to sindy.compat.pysindy and compare its stdout byte-for-byte with PySINDy 2.1.0 (sindy-ref).
Writes results/install_gate/<UTC timestamp>/{summary.json, *.log}.  Exit 0 iff every check passes.
Usage: ~/anaconda3/envs/sindy-dev/bin/python research/m3/clean_install_gate.py
"""
import datetime
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEV = Path.home() / "anaconda3/envs/sindy-dev"
REF_PY = Path.home() / "anaconda3/envs/sindy-ref/bin/python"
SITE = DEV / "lib/python3.11/site-packages"
KEEP = ("numpy", "numpy.libs", "scipy", "scipy.libs")


def run(cmd, log, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    log.write_text(f"$ {' '.join(map(str, cmd))}\n--- rc={p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    return p


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results/install_gate" / stamp
    out.mkdir(parents=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "pyproject.toml", "examples"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        p = run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", str(tmp / "whl"),
                 str(ROOT)], out / "01_wheel.log")
        wheels = list((tmp / "whl").glob("sindy-*.whl"))
        checks["wheel_built"] = p.returncode == 0 and len(wheels) == 1
        run([sys.executable, "-m", "venv", "--without-pip", str(tmp / "venv")], out / "02_venv.log")
        py = tmp / "venv/bin/python"
        site = next((tmp / "venv/lib").glob("python3*/site-packages"))
        for name in os.listdir(SITE):
            if name.split("-")[0] in KEEP or name.startswith(("numpy-", "scipy-")):
                os.symlink(SITE / name, site / name)
        with zipfile.ZipFile(wheels[0]) as z:
            z.extractall(site)
        installed = sorted(os.listdir(site))
        (out / "03_site_packages.txt").write_text("\n".join(installed) + "\n")
        # every loaded module with a file must live in the stdlib or in numpy/scipy/sindy
        probe = ("import sys, os, sysconfig, json, sindy\n"
                 "std = os.path.realpath(sysconfig.get_paths()['stdlib'])\n"
                 "ok = ('numpy', 'scipy', 'sindy', 'numpy.libs', 'scipy.libs')\n"
                 "site = os.path.realpath(sysconfig.get_paths()['purelib'])\n"
                 "dev = os.path.realpath(" + repr(str(SITE)) + ")\n"
                 "bad = []\n"
                 "for n, m in list(sys.modules.items()):\n"
                 "    f = getattr(m, '__file__', None)\n"
                 "    if not f: continue\n"
                 "    f = os.path.realpath(f)\n"
                 "    if f.startswith(std): continue\n"
                 "    rel = [os.path.relpath(f, b) for b in (site, dev) if f.startswith(b)]\n"
                 "    if not rel or rel[0].split(os.sep)[0] not in ok: bad.append((n, f))\n"
                 "print(json.dumps({'top': sorted({k.split('.')[0] for k in sys.modules if k.split('.')[0] in ok}), "
                 "'outside': bad}))")
        p = run([str(py), "-I", "-c", probe], out / "04_import.log", cwd=tmp)
        checks["import_ok"] = p.returncode == 0
        info = json.loads(p.stdout) if p.returncode == 0 else {"top": [], "outside": ["probe failed"]}
        checks["packages_loaded"] = info["top"]
        checks["modules_outside_numpy_scipy_sindy_stdlib"] = info["outside"]
        checks["only_numpy_scipy"] = p.returncode == 0 and not info["outside"]
        p = run([str(py), "-I", str(ROOT / "examples/quickstart.py")], out / "05_quickstart.log", cwd=tmp)
        checks["quickstart_ok"] = p.returncode == 0 and "QUICKSTART OK" in p.stdout
        p = run([sys.executable, str(ROOT / "sindy-bench/tools/legacy_example.py"), "tutorial_1",
                 "--cand-python", str(py), "--ref-python", str(REF_PY)], out / "06_tutorial_1.log")
        res = json.loads(p.stdout) if p.returncode == 0 else {}
        (out / "06_tutorial_1.json").write_text(json.dumps(res, indent=1))
        checks["tutorial_1_rc"] = [res.get("reference", {}).get("rc"), res.get("candidate", {}).get("rc")]
        checks["tutorial_1_identical_stdout"] = bool(res.get("identical_stdout"))
    ok = all(checks[k] for k in ("wheel_built", "import_ok", "only_numpy_scipy", "quickstart_ok",
                                 "tutorial_1_identical_stdout")) and checks["tutorial_1_rc"] == [0, 0]
    summary = {"commit": head, "src_dirty": dirty, "timestamp": stamp, "passed": ok, "checks": checks,
               "numpy_scipy_source": str(SITE), "site_packages": installed}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
