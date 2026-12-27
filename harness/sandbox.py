"""Worker sandbox: run a command in fresh user + mount namespaces with private paths masked.

The private directory (hidden evaluation fixtures) is covered by an empty, read-only tmpfs
inside the worker's mount namespace, so a sandboxed worker cannot read it even though it runs
under the same UID. This is accidental-access protection for agent-launched workers, not a
security boundary against an unsandboxed process (see research/DECISIONS.md D-0004).
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path

from .config import PRIVATE_DIR


def available() -> bool:
    if shutil.which("unshare") is None:
        return False
    r = subprocess.run(["unshare", "-r", "-m", "true"], capture_output=True)
    return r.returncode == 0


def wrap(cmd: list[str], masked: list[Path] | None = None) -> list[str]:
    """Return a command that runs ``cmd`` with each masked path hidden behind an empty tmpfs."""
    masked = [PRIVATE_DIR] if masked is None else masked
    mounts = " && ".join(
        f"mount -t tmpfs -o ro,size=1k,mode=000 sindy-masked {shlex.quote(str(p))}"
        for p in masked if Path(p).exists()
    ) or "true"
    # Masks are created in an outer user+mount namespace, then the worker is exec'd inside a
    # *nested* user+mount namespace. Mounts inherited across a user-namespace boundary are
    # locked (MNT_LOCKED), so the worker cannot unmount the mask. A single namespace is NOT
    # sufficient: namespace-root can simply `umount` the tmpfs (FAILURES.md F-0001).
    script = f"{mounts} && exec unshare -U -m -r -- \"$@\""
    return ["unshare", "-r", "-m", "--", "sh", "-c", script, "sindy-sandbox", *cmd]
