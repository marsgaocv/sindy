"""M0 gate: a sandboxed worker cannot read the private dummy fixture (and the probe is real)."""
import json
import subprocess
import sys

import yaml
from conftest import ROOT, only_run

sys.path.insert(0, str(ROOT))
from harness import config, sandbox  # noqa: E402

FIXTURE = config.PRIVATE_DIR / "dummy_hidden_case.txt"


def test_fixture_exists_outside_tree():
    assert FIXTURE.exists(), "create the harmless dummy fixture (see docs/reproducibility.md)"
    assert not FIXTURE.resolve().is_relative_to(ROOT.resolve())


def _bench(h, tmp_path, sandboxed):
    p = yaml.safe_load((ROOT / "experiments" / "m0-selftest-private-v1.yaml").read_text())
    p["sandbox"] = sandboxed
    p["params"]["private_path"] = str(FIXTURE)
    f = tmp_path / "private.yaml"
    f.write_text(yaml.safe_dump(p))
    r = h("bench", "--protocol", str(f), "--adapter", "synthetic")
    res = json.loads(next((only_run(h.runs) / "cases").glob("*.json")).read_text())
    return r, res


def test_sandboxed_worker_cannot_read_private(h, tmp_path):
    r, res = _bench(h, tmp_path, sandboxed=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert res["metrics"]["private_readable"] is False


def test_unsandboxed_control_can_read(h, tmp_path):
    """Positive control: without the sandbox the same probe reads the file and fails loudly."""
    r, res = _bench(h, tmp_path, sandboxed=False)
    assert res["status"] == "failed" and "ISOLATION BREACH" in res["failure_reason"]


def test_worker_cannot_unmask():
    cmd = sandbox.wrap(["sh", "-c", f"umount {config.PRIVATE_DIR} 2>/dev/null; "
                                    f"umount -l {config.PRIVATE_DIR} 2>/dev/null; cat {FIXTURE}"])
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert "HARMLESS-DUMMY" not in r.stdout
    assert r.returncode != 0


def test_proc_and_bind_routes_blocked():
    """Review: /proc/<host pid>/root and bind-mount routes to the private dir are blocked."""
    host = __import__("os").getpid()
    probe = (f"cat /proc/{host}/root{FIXTURE} 2>/dev/null; "
             f"mkdir -p /tmp/sindy-probe-$$ && mount --bind {config.PRIVATE_DIR.parent} "
             f"/tmp/sindy-probe-$$ 2>/dev/null && cat /tmp/sindy-probe-$$/{config.PRIVATE_DIR.name}/"
             f"{FIXTURE.name}; exit 0")
    r = subprocess.run(sandbox.wrap(["sh", "-c", probe]), capture_output=True, text=True)
    assert "HARMLESS-DUMMY" not in r.stdout
