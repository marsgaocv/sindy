"""Resolve a git merge conflict in research/EXPERIMENT_LOG.jsonl (append-only journal).

Keeps every event of "ours" in order, then appends the events of "theirs" that are not already
present; theirs' events whose event_id collides are renumbered after the current maximum and
keep their original ID in `renumbered_from` (as first done by hand for the M4 Q-08 merge).

Usage (during a conflicted merge): python -m harness.merge_journal <theirs-branch-label>
"""
import json
import subprocess
import sys

PATH = "research/EXPERIMENT_LOG.jsonl"


def _stage(n):
    out = subprocess.run(["git", "show", f":{n}:{PATH}"], capture_output=True, text=True,
                         check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


def main(label):
    ours, theirs = _stage(2), _stage(3)
    seen = set(ours)
    events = [json.loads(line) for line in ours]
    ids = {e["event_id"] for e in events}
    n = max(int(i[1:]) for i in ids)
    added = []
    for line in theirs:
        if line in seen:
            continue
        e = json.loads(line)
        if e["event_id"] in ids:
            n += 1
            e["renumbered_from"] = f"{e['event_id']}@{label}"
            e["event_id"] = f"E{n:04d}"
        ids.add(e["event_id"])
        events.append(e)
        added.append(e["event_id"])
    with open(PATH, "w") as f:
        f.write("".join(json.dumps(e) + "\n" for e in events))
    subprocess.run(["git", "add", PATH], check=True)
    print(f"kept {len(ours)}, added {len(added)}: {added[:3]}...{added[-3:]}")


if __name__ == "__main__":
    main(sys.argv[1])
