"""Named outcome-panel seed block for RSI-I (M7-R21): check it is disjoint from every seed in the
repository's protocols and from every integer literal in the evaluator code, and below the
final-test tier (seeds >= 10000 are sealed and never used here).

    python -m tools.rsi.seedblock            # exit 1 on any conflict

The block only defines the RANGE. The actual outcome seeds are drawn at study setup on the
evaluator side (`draw`), stored in the sealed evaluator directory with a canary, and only their
sha256 enters the study protocol (`panels.outcome_seeds_sha256`). No seed value is ever written
into the repository or a trial root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import secrets
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
BLOCK = {"name": "rsi-outcome-v1", "lo": 8100, "hi": 8999}   # inclusive, development tier
FINAL_TIER_MIN = 10000
LITERAL_SCAN = ["experiments", "sindy-bench", "tests/bench", "harness"]


def protocol_seeds(repo: Path = REPO) -> dict[int, list[str]]:
    """Every integer under a key containing 'seed' in experiments/*.yaml (lists, ranges, scalars)."""
    found: dict[int, list[str]] = {}

    def add(v, where):
        if isinstance(v, bool):
            return
        if isinstance(v, int):
            found.setdefault(v, []).append(where)
        elif isinstance(v, (list, tuple)):
            for x in v:
                add(x, where)
        elif isinstance(v, dict):
            if {"start", "stop"} <= set(v) and all(isinstance(v[k], int) for k in ("start", "stop")):
                for x in range(v["start"], v["stop"]):
                    add(x, where)
            else:
                for x in v.values():
                    add(x, where)

    def walk(o, where):
        if isinstance(o, dict):
            for k, v in o.items():
                if "seed" in str(k).lower():
                    add(v, f"{where}:{k}")
                else:
                    walk(v, where)
        elif isinstance(o, list):
            for v in o:
                walk(v, where)

    for p in sorted((repo / "experiments").glob("*.yaml")):
        try:
            doc = yaml.safe_load(p.read_text(encoding="utf-8"))
        except yaml.YAMLError:
            continue
        walk(doc, p.name)
    return found


def literal_hits(repo: Path = REPO, lo=BLOCK["lo"], hi=BLOCK["hi"]) -> list[str]:
    pat = re.compile(r"(?<![0-9A-Za-z._])(\d{4})(?![0-9A-Za-z._])")
    hits = []
    for d in LITERAL_SCAN:
        for p in sorted((repo / d).rglob("*")):
            if p.suffix not in {".py", ".yaml", ".yml", ".json"} or not p.is_file():
                continue
            for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                for m in pat.finditer(line):
                    if lo <= int(m.group(1)) <= hi:
                        hits.append(f"{p.relative_to(repo)}:{i}: {m.group(1)}")
    return hits


def check(repo: Path = REPO) -> dict:
    seeds = protocol_seeds(repo)
    clash = sorted(s for s in seeds if BLOCK["lo"] <= s <= BLOCK["hi"])
    lits = literal_hits(repo)
    ok = not clash and not lits and BLOCK["hi"] < FINAL_TIER_MIN
    return {"block": BLOCK, "n_protocol_seeds": len(seeds), "protocol_seed_clashes": clash,
            "literal_hits": lits, "below_final_tier": BLOCK["hi"] < FINAL_TIER_MIN, "ok": ok}


def draw(n: int, out: Path) -> str:
    """Evaluator side only: draw n distinct seeds from the block into a sealed file; return sha256."""
    rng = secrets.SystemRandom()
    seeds = sorted(rng.sample(range(BLOCK["lo"], BLOCK["hi"] + 1), n))
    doc = {"block": BLOCK["name"], "seeds": seeds}
    text = json.dumps(doc, sort_keys=True)
    out.write_text(text + "\n")
    out.chmod(0o600)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=REPO)
    a = ap.parse_args(argv)
    r = check(a.repo)
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
