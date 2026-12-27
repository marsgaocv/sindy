"""Paths, registries, budget and code identity."""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
RESEARCH = ROOT / "research"
# Overridable so the harness self-tests never write into the real journal or results tree.
GLOBAL_LOG = Path(os.environ.get("SINDY_GLOBAL_LOG", RESEARCH / "EXPERIMENT_LOG.jsonl"))
RUNS = Path(os.environ.get("SINDY_RUNS_DIR", ROOT / "results" / "runs"))
PRIVATE_DIR = Path(os.environ.get("SINDY_PRIVATE_DIR", Path.home() / "sindy_private"))
UPSTREAM_DIR = Path.home() / "sindy_upstream"


def load_yaml(path: Path) -> Any:
    with open(path) as fh:
        return yaml.safe_load(fh)


def budget() -> dict[str, Any]:
    return load_yaml(ROOT / "experiments" / "budget.yaml")


def adapters() -> dict[str, Any]:
    return load_yaml(ROOT / "harness" / "adapters.yaml")


def envs() -> dict[str, Any]:
    raw = load_yaml(ROOT / "harness" / "envs.yaml")
    for v in raw.values():
        v["python"] = os.path.expanduser(v["python"])
    return raw


def env_python(name: str) -> str:
    return envs()[name]["python"]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def code_identity() -> dict[str, Any]:
    """Commit, tree and a hash of uncommitted changes, so dirty runs are distinguishable."""
    head = _git("rev-parse", "--verify", "-q", "HEAD") or "no-commit"
    diff = _git("diff", "HEAD") if head != "no-commit" else ""
    untracked = _git("ls-files", "--others", "--exclude-standard")
    h = hashlib.sha256()
    h.update(diff.encode())
    for rel in sorted(untracked.splitlines()):
        p = ROOT / rel
        if p.is_file() and not rel.startswith("results/"):
            h.update(rel.encode())
            h.update(p.read_bytes())
    dirty = bool(diff or [u for u in untracked.splitlines() if not u.startswith("results/")])
    return {"commit": head, "dirty": dirty, "dirty_hash": h.hexdigest()[:16] if dirty else None,
            "branch": _git("symbolic-ref", "--short", "-q", "HEAD") or "detached"}


def env_identity(name: str) -> dict[str, Any]:
    """Hash of `pip freeze` for an environment (lock files live in envs/)."""
    py = env_python(name)
    out = subprocess.run([py, "-m", "pip", "freeze", "--all"], capture_output=True, text=True)
    frozen = out.stdout
    ver = subprocess.run([py, "-c", "import sys;print(sys.version.split()[0])"],
                         capture_output=True, text=True).stdout.strip()
    return {"env": name, "python": ver, "freeze_sha256": hashlib.sha256(frozen.encode()).hexdigest()[:16],
            "freeze": frozen}
