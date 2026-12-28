"""SHA-256 freeze manifest of SINDy-Bench protocol v2 and the M7 construction checkpoint.

    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/freeze_manifest_v2.py          # write
    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/freeze_manifest_v2.py --check  # verify

Writes research/bench/FREEZE_MANIFEST_v2.json. It covers every file of the v1 manifest (the
three declared runner edits included at their current content), the v2 additions
(docs/bench/SINDY_BENCH_PROTOCOL_v2.md §8 V2-1), the production package `src/sindy` (review
M7-R22: v1 did not hash it) and the frozen RSI-I design (D-0031 (7)). The v1 manifest is left
untouched as historical evidence. tests/bench/test_bench_freeze.py checks this manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_manifest as v1  # noqa: E402

ROOT = v1.ROOT
MANIFEST = ROOT / "research" / "bench" / "FREEZE_MANIFEST_v2.json"
VERSION = "freeze-manifest-v2"

GROUPS_V2 = {
    "v2_runner": ["harness/case_v2.py", "h"],
    "v2_scorer": ["sindy-bench/sindy_bench/evaluate_v2.py", "sindy-bench/sindy_bench/bench2.py",
                  "sindy-bench/sindy_bench/refscale.py",
                  "research/bench/reference_scales_v2.json"],
    "v2_analysis": ["sindy-bench/tools/bench_analysis_v2.py", "sindy-bench/tools/rescore.py",
                    "sindy-bench/tools/protocols_v2.py",
                    "sindy-bench/tools/freeze_manifest_v2.py"],
    "v2_protocols": "experiments/m7-*-v2.yaml",
    "v2_catalog": ["research/bench/panel_spec_v2.yaml"],
    "v2_documents": ["docs/bench/SINDY_BENCH_PROTOCOL_v2.md"],
    "package": "src/sindy/**/*.py",
    "rsi_i_design": ["research/rsi/RSI_I_DESIGN-v1.md", "research/rsi/rsi_trial_schema.yaml",
                     "tools/rsi/workspace_spec.yaml", "tools/rsi/leak_allowlist.yaml",
                     "research/rsi/CONTINUOUS_TRACK.md"],
}


def files() -> dict[str, str]:
    out = dict(v1.files())
    for g, spec in GROUPS_V2.items():
        paths = sorted(str(p.relative_to(ROOT)) for p in ROOT.glob(spec)) \
            if isinstance(spec, str) else spec
        for p in paths:
            out[p] = g
    return out


def compute() -> dict:
    fs = files()
    missing = [p for p in fs if not (ROOT / p).exists()]
    if missing:
        raise FileNotFoundError(f"freeze manifest files missing: {missing}")
    dirty = sorted(set(v1._git("status", "--porcelain", "--", *fs).splitlines()))
    return {"manifest_version": VERSION,
            "status": "FROZEN at M7 (protocol v2, D-0031)",
            "git_commit": v1._git("rev-parse", "HEAD"),
            "files_differing_from_commit": [d[3:] for d in dirty],
            "files": {p: {"group": g, "sha256": v1.sha256(ROOT / p)} for p, g in fs.items()}}


def check() -> list[str]:
    m, old = compute(), json.loads(MANIFEST.read_text())
    return sorted(p for p in set(m["files"]) | set(old["files"])
                  if m["files"].get(p, {}).get("sha256") != old["files"].get(p, {}).get("sha256"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        bad = check()
        print(json.dumps({"differing": bad}))
        return 1 if bad else 0
    m = compute()
    MANIFEST.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    print(f"{len(m['files'])} files; commit {m['git_commit'][:12]}; "
          f"{len(m['files_differing_from_commit'])} differing from it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
