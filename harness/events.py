"""Append-only, schema-validated event journals.

Two journal kinds:
* the global journal ``research/EXPERIMENT_LOG.jsonl`` (session, run and decision events), and
* one per-run journal ``results/runs/<RUN_ID>/events.jsonl`` (case-level events).

Each journal has exactly one writer at a time: appends take an exclusive ``fcntl`` lock and
an in-process ``threading.Lock``, write one full line and ``fsync``. Event IDs are
``<journal-prefix><sequence>`` and are assigned under the lock, so they are unique and ordered.
Missing telemetry must be recorded as the string ``"unavailable"``; never invent numbers.
"""
from __future__ import annotations

import datetime as _dt
import fcntl
import json
import os
import threading
from pathlib import Path
from typing import Any, Iterator

from . import schemas

_LOCK = threading.Lock()

# Keys that must never appear in an event (secrets / private reasoning).
_FORBIDDEN_KEYS = {"api_key", "token_secret", "password", "private_reasoning", "credentials"}


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="milliseconds")


def read(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with path.open() as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:  # a torn final line after SIGKILL
                out.append({"type": "corrupt_line", "line": lineno, "error": str(exc)})
    return out


def iter_events(path: Path, type_: str | None = None) -> Iterator[dict[str, Any]]:
    for ev in read(path):
        if type_ is None or ev.get("type") == type_:
            yield ev


def _check_forbidden(obj: Any, where: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _FORBIDDEN_KEYS:
                raise ValueError(f"forbidden key {k!r} in event{where}")
            _check_forbidden(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for v in obj:
            _check_forbidden(v, where)


def append(path: Path, type_: str, prefix: str = "E", **fields: Any) -> dict[str, Any]:
    """Validate and append one event; returns the stored event."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _check_forbidden(fields)
    with _LOCK:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            seq = _next_seq(path, prefix)
            ev = {"schema": "event/v1", "event_id": f"{prefix}{seq:04d}", "type": type_,
                  "ts": now(), "pid": os.getpid(), **fields}
            schemas.validate_event(ev)
            data = (json.dumps(ev, sort_keys=False, default=str) + "\n").encode()
            size = os.fstat(fd).st_size
            if size and os.pread(fd, 1, size - 1) != b"\n":
                data = b"\n" + data   # isolate a torn line left by a killed writer
            os.write(fd, data)
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    return ev


def _next_seq(path: Path, prefix: str) -> int:
    best = -1
    for ev in read(path):
        eid = ev.get("event_id", "")
        if eid.startswith(prefix) and eid[len(prefix):].isdigit():
            best = max(best, int(eid[len(prefix):]))
    return best + 1
