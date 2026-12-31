"""FREEZE_MANIFEST_v3 (E1 re-freeze, D-0046): versioned development baselines after the E1 tuning
defaults. v1 and v2 stay unchanged as the M7 record. v3 lists, per setting, the baseline run
(M7 run where unaffected, E1 run otherwise), the SHA-256 of every file of each new run (including
the git-ignored output arrays), the protocols, the registry patch used to run the API v2 adapter
copies (harness files stay frozen), and the bitwise identity evidence for the unaffected setting.
Usage: freeze_manifest_v3.py --write | --check
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/bench/FREEZE_MANIFEST_v3.json"
RUNS = ROOT / "results/runs"
EVID = ROOT / "results/m8f/e1_freeze_r3"            # final round (after review round 1)
NEW = {n: (EVID / f"run_id_{n}.txt").read_text().strip() for n in ("selected", "history")}
IDENTITY = {"default": (EVID / "run_id_default.txt").read_text().strip()}
SUPERSEDED = {   # earlier E1 rounds, kept as evidence (review round 1 changed the code after them)
    "round1_selected": "R20261230-214600-m8f-e1-baseline-selected-v1-candidate_v2-899e",
    "round1_history": "R20261230-214602-m8f-e1-baseline-history-v1-m6c_pilot_v2-cd26",
    "round1_default_identity": "R20261230-214554-m8b-identity-default-v2-candidate_v2-08d8"}
M7 = {"default": "R20261228-044147-m7-baseline-default-v2-candidate-eb38",
      "selected": "R20261228-044154-m7-baseline-selected-v2-candidate-f4e7",
      "reference": "R20261228-044200-m7-baseline-reference-v2-reference-2d79",
      "history": "R20261228-044203-m7-baseline-history-v2-m6c_pilot-d9e9"}
FILES = ["experiments/m8f-e1-baseline-selected-v1.yaml", "experiments/m8f-e1-baseline-history-v1.yaml",
         "experiments/m8b-identity-default-v2.yaml", "results/m8b/identity/final/adapters_registry_v2.patch",
         "sindy-bench/adapters/sindy_candidate_v2.py", "sindy-bench/adapters/m6c_pilot_v2.py",
         "sindy-bench/tools/compare_runs.py", "sindy-bench/tools/e1_refreeze_diff.py",
         "research/bench/FREEZE_MANIFEST_v1.json", "research/bench/FREEZE_MANIFEST_v2.json",
         "docs/bench/SINDY_BENCH_PROTOCOL_v2_AMENDMENT_E1.md"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_digest(run):
    """SHA-256 over the sorted (relative path, file sha) list of every file in the run."""
    base = RUNS / run
    rows = sorted((str(p.relative_to(base)), sha(p)) for p in base.rglob("*") if p.is_file())
    h = hashlib.sha256("\n".join(f"{a} {b}" for a, b in rows).encode()).hexdigest()
    return {"files": len(rows), "sha256_tree": h}


def build():
    code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                          text=True).stdout.strip()
    return {
        "manifest_version": "freeze-manifest-v3",
        "status": "FROZEN: E1 re-freeze of the development baselines (D-0046)",
        "code_of_runs": (EVID / "code.txt").read_text().strip(),
        "protocol_amendment": "docs/bench/SINDY_BENCH_PROTOCOL_v2_AMENDMENT_E1.md",
        "superseded_runs": SUPERSEDED,
        "manifest_written_at_commit": code,
        "baselines": {"default": {"run": M7["default"], "status": "M7 baseline, unchanged",
                                  "identity_run": IDENTITY["default"],
                                  "evidence": "results/m8f/e1_freeze_r3/compare_default.txt"},
                      "reference": {"run": M7["reference"], "status": "M7 baseline, unchanged (PySINDy; package not used)"},
                      "selected": {"run": NEW["selected"], "supersedes": M7["selected"],
                                   "evidence": "results/m8f/e1_freeze_r3/diff_selected.json"},
                      "history": {"run": NEW["history"], "supersedes": M7["history"],
                                  "evidence": "results/m8f/e1_freeze_r3/diff_history.json"}},
        "runs": {r: run_digest(r) for r in list(NEW.values()) + list(IDENTITY.values())},
        "files": {f: sha(ROOT / f) for f in FILES +
                  sorted(str(p.relative_to(ROOT)) for p in EVID.glob("*") if p.is_file())},
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        OUT.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n")
        print("written", OUT)
    else:
        cur, old = build(), json.load(open(OUT))
        diff = {k: [x for x in old[k] if old[k][x] != cur[k].get(x)] for k in ("runs", "files")}
        print(json.dumps({"ok": not any(diff.values()), "differing": diff}))
        sys.exit(0 if not any(diff.values()) else 1)
