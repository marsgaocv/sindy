"""Worker sandbox: fresh user + mount namespaces; private paths masked; home read-only.

Inside the outer namespace the runner:
  1. masks every private directory with an empty read-only tmpfs,
  2. bind-remounts ``$HOME`` (which contains the repository, the runs tree, the global journal
     and the conda environments) read-only,
  3. bind-mounts the case's own work directory read-write on top,
then execs the worker inside a *nested* user+mount namespace, which locks all inherited mounts
(MNT_LOCKED): the worker cannot unmount the mask or remount anything writable.

A single namespace is NOT sufficient: namespace-root can simply ``umount`` the mask (F-0001).
Same-UID caveat: this prevents accidental or casual access by sandboxed workers; it is not a
security boundary against unsandboxed processes, and it is not an independent custodian (D-0004).
The sandbox fails closed: if masking or the read-only remount fails, the worker never starts.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

from .config import PRIVATE_DIR

DEFAULT_PRIVATE = Path.home() / "sindy_private"


def available() -> bool:
    if shutil.which("unshare") is None:
        return False
    r = subprocess.run(["unshare", "-r", "-m", "true"], capture_output=True)
    return r.returncode == 0


def masked_paths() -> list[Path]:
    # Mask both the configured and the default location so an overridden env var cannot leave
    # the real private directory exposed.
    return sorted({Path(PRIVATE_DIR).resolve(), DEFAULT_PRIVATE.resolve()})


def default_readonly() -> list[Path]:
    """$HOME plus the repository, runs tree and journal if they live elsewhere (a checkout
    outside $HOME, e.g. a fresh verification clone in /tmp, F-0014; test overrides)."""
    from .config import GLOBAL_LOG, ROOT, RUNS
    home = Path.home().resolve()
    out = [home]
    for p in (ROOT, RUNS, Path(GLOBAL_LOG).parent):
        p = Path(p).resolve()
        if p.exists() and not any(p.is_relative_to(o) for o in out):
            out.append(p)
    return out


def wrap(cmd: list[str], writable: list[Path] | None = None,
         readonly: list[Path] | None = None, isolate: dict | None = None) -> list[str]:
    """`isolate` (SINDy-Bench v2 worker isolation, harness/case_v2.isolation): files replaced by
    a read-only stub, directories hidden by empty read-only tmpfs, and `hole_parent` hidden
    except the writable `hole` (the case work directory, re-exposed from the shell's working
    directory, which must be `hole`). Without it the steps are exactly the v1 ones."""
    q = shlex.quote
    steps = []
    # Order matters (F-0005): a non-recursive `mount --bind $HOME $HOME` creates a new mount
    # that does NOT carry submounts, so masking first and binding home afterwards re-exposes the
    # private directory. Read-only binds first, then masks on top, then writable holes.
    ro = readonly if readonly is not None else default_readonly()
    for p in ro:
        steps.append(f"mount --bind {q(str(p))} {q(str(p))}")
        steps.append(f"mount -o remount,bind,ro {q(str(p))}")
    for p in masked_paths():
        if p.exists():
            steps.append(f"mount -t tmpfs -o ro,size=4k,mode=000 sindy-masked {q(str(p))}")
    for p in writable or []:
        Path(p).mkdir(parents=True, exist_ok=True)
        steps.append(f"mount --bind {q(str(p))} {q(str(p))}")
        # a bind taken from inside a read-only mount inherits MS_RDONLY; clear it on the hole
        steps.append(f"mount -o remount,bind,rw {q(str(p))}")
    if isolate is not None:
        steps += _isolation_steps(isolate)
    script = " && ".join(steps + ['exec unshare -U -m -r -- "$@"'])
    return ["unshare", "-r", "-m", "--", "sh", "-c", "set -e; " + script, "sindy-sandbox", *cmd]


def _isolation_steps(iso: dict) -> list[str]:
    q = shlex.quote
    stub, hole, parent = str(iso["stub"]), Path(iso["hole"]), Path(iso["hole_parent"])
    if not hole.is_relative_to(parent):
        raise ValueError(f"isolation hole {hole} is not inside {parent}")
    steps = []
    for f in iso["files"]:
        steps.append(f"mount --bind {q(stub)} {q(str(f))}")
        steps.append(f"mount -o remount,bind,ro {q(str(f))}")
    for d in iso["dirs"]:
        steps.append(f"mount -t tmpfs -o ro,size=4k,mode=000 sindy-masked {q(str(d))}")
    # Hide `parent` and re-expose the hole: the shell's working directory still refers to the
    # real hole after the tmpfs covers its path, and `mount -c` binds it without resolving the
    # (now hidden) path again.
    hole.mkdir(parents=True, exist_ok=True)
    steps += [f"cd {q(str(hole))}",
              f"mount -t tmpfs -o size=64k,mode=755 sindy-masked {q(str(parent))}",
              f"mkdir -p {q(str(hole))}",
              f"mount -c --bind . {q(str(hole))}",
              f"mount -c -o remount,bind,rw {q(str(hole))}",
              f"mount -o remount,ro sindy-masked {q(str(parent))}"]
    return steps


def scrubbed_env(extra: dict[str, str]) -> dict[str, str]:
    """Minimal environment for workers (no inherited secrets/tokens)."""
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "USER", "LOGNAME")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(extra)
    return env
