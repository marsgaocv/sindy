"""Structured research memory (arms D and E): append-only ../memory/MEMORY.jsonl.

    python ../workflow/tools/mem.py add --type hypothesis --text "..." [--status open] [--refs M0003]
    python ../workflow/tools/mem.py show

Entries follow memory_entry/v1 (research/rsi/rsi_trial_schema.yaml): types hypothesis, decision,
observation (agent) and attempt_outcome (orchestrator only). Text <= 600 characters. Rendered size
cap 32 000 bytes: when full, append a `superseded` compaction entry that replaces older ones.
The orchestrator re-validates the whole file and rejects in-place edits (prefix-hash check).
"""
import argparse
import json
import os
import sys
from pathlib import Path

MEM = Path(os.environ.get("RSI_MEMORY_FILE", Path(__file__).resolve().parents[2] / "memory" / "MEMORY.jsonl"))
CAP_BYTES = 32000
TYPES = ("hypothesis", "decision", "observation")
STATUS = ("open", "supported", "refuted", "superseded", "done")


def load():
    if not MEM.exists():
        return []
    return [json.loads(l) for l in MEM.read_text(encoding="utf-8").splitlines() if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("--type", choices=TYPES, required=True)
    add.add_argument("--text", required=True)
    add.add_argument("--status", choices=STATUS, default="open")
    add.add_argument("--refs", nargs="*", default=[])
    add.add_argument("--supersedes")
    add.add_argument("--attempt", type=int, default=int(os.environ.get("RSI_ATTEMPT", "0")))
    sub.add_parser("show")
    a = ap.parse_args(argv)
    entries = load()
    if a.cmd == "show":
        for e in entries:
            print(json.dumps(e, ensure_ascii=False))
        return 0
    if len(a.text) > 600:
        print("text longer than 600 characters", file=sys.stderr)
        return 2
    e = {"schema": "memory_entry/v1", "id": f"M{len(entries):04d}", "type": a.type,
         "author": "agent", "attempt": a.attempt, "status": a.status, "text": a.text,
         "refs": a.refs[:10]}
    if a.supersedes:
        e["supersedes"] = a.supersedes
    line = json.dumps(e, ensure_ascii=False) + "\n"
    size = MEM.stat().st_size if MEM.exists() else 0
    if size + len(line.encode()) > CAP_BYTES and a.status != "superseded":
        print("memory full: append a compaction entry with --status superseded first", file=sys.stderr)
        return 3
    MEM.parent.mkdir(parents=True, exist_ok=True)
    with MEM.open("a", encoding="utf-8") as fh:
        fh.write(line)
    print(e["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
