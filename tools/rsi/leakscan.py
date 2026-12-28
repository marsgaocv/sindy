"""RSI-I canary-based leak scanner (RSI_I_DESIGN.md section 3.3; replaces the substring patterns
that M7-R2 showed would invalidate every trial).

Two kinds of evidence, with different consequences:

1. **Canary tokens** (automatic invalidation). Random tokens `RSICANARY-<32 hex>` are planted
   ONLY in sealed / evaluator-side material: the outcome-panel seed file, evaluator truth and
   evaluation records, the evaluator journal and transcript store, sibling trial roots, the
   orchestrator environment. They never occur in anything a trial receives, so a hit anywhere in
   a trial root, its git objects or its transcripts can only come from a leak.
2. **Exclusion index** built by `sanitize.build_exclusion_index` (set difference against the
   sanitised tree, plus the explicit allowlist `leak_allowlist.yaml`):
   - a file whose git blob id equals an excluded file's blob id, or a forbidden path present
     -> automatic invalidation (verbatim copy of excluded repository material);
   - a fingerprint window (6 significant lines) shared with excluded text but absent from the
     sanitised tree -> `needs_review`: a blind reviewer (sees the fragment and its source path,
     never the arm or any outcome) decides; this alone never invalidates.

    python -m tools.rsi.leakscan new-canary --label outcome_seeds --registry R.json
    python -m tools.rsi.leakscan plant --dir <sealed_dir> --label eval_private --registry R.json
    python -m tools.rsi.leakscan scan --trial <trial_root> --registry R.json --index I.json \
        [--transcripts DIR ...] [--report out.json]

Exit status of `scan`: 0 pass, 1 leak (invalid), 2 pass but needs blind review.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

import yaml

from tools.rsi.sanitize import (SPEC_DEFAULT, forbidden_hits, git_blob_id, load_spec, shingles)

HERE = Path(__file__).resolve().parent
CANARY_PREFIX = "RSICANARY-"
CANARY_RE = re.compile(r"RSICANARY-([0-9a-f]{32})")
ALLOWLIST_DEFAULT = HERE / "leak_allowlist.yaml"
MAX_SCAN_BYTES = 64 << 20


# ----------------------------------------------------------------------------- canaries
def new_canary() -> str:
    return CANARY_PREFIX + secrets.token_hex(16)


def _load_registry(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"schema": "canary_registry/v1", "canaries": []}


def register(registry_path: Path, token: str, label: str, location: str) -> dict:
    reg = _load_registry(registry_path)
    entry = {"label": label, "location": location, "token": token,
             "token_sha256": hashlib.sha256(token.encode()).hexdigest()}
    reg["canaries"].append(entry)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(reg, indent=1) + "\n")
    os.chmod(registry_path, 0o600)
    return entry


def plant_in_dir(sealed_dir: Path, label: str, registry_path: Path) -> dict:
    """Plant a canary file in a sealed/evaluator directory (never in a trial root)."""
    sealed_dir = Path(sealed_dir)
    tok = new_canary()
    f = sealed_dir / ".rsi_canary"
    f.write_text(tok + "\n")
    return register(registry_path, tok, label, str(f))


def embed_in_record(record: dict, label: str, registry_path: Path, location: str) -> dict:
    """Add a `_canary` field to an evaluator-side record (seed file, truth, evaluation record).
    Feedback filters whitelist fields, so `_canary` can never reach a feedback payload."""
    tok = new_canary()
    record["_canary"] = tok
    register(registry_path, tok, label, location)
    return record


def canary_patterns(registry: dict) -> list[tuple[str, bytes]]:
    """Byte patterns per canary: hex body (lower and upper case) and base64 of the full token."""
    pats = []
    for c in registry["canaries"]:
        tok = c["token"]
        body = tok[len(CANARY_PREFIX):]
        for p in {body, body.upper()}:
            pats.append((c["label"], p.encode()))
        pats.append((c["label"], base64.b64encode(tok.encode()).rstrip(b"=")[:40]))
    return pats


# ----------------------------------------------------------------------------- scanning
def _iter_files(root: Path, skip_prefixes: list[str]):
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = [d for d in dirnames
                       if not any((rel_dir + d + "/").startswith(s) for s in skip_prefixes)]
        for f in filenames:
            rel = rel_dir + f
            if any(rel.startswith(s) for s in skip_prefixes):
                continue
            yield rel, Path(dirpath) / f


def _git_objects(repo: Path):
    """Yield (object id, decompressed content) of every object in a repository (loose + packed)."""
    if not (repo / ".git").exists():
        return
    ids = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch-all-objects",
                          "--batch-check=%(objectname)"], capture_output=True)
    if ids.returncode != 0:
        yield "git-error", ids.stderr
        return
    p = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch"], input=ids.stdout,
                       capture_output=True)
    data, i = p.stdout, 0
    while i < len(data):
        nl = data.index(b"\n", i)
        oid, _typ, size = data[i:nl].split()
        size = int(size)
        yield oid.decode(), data[nl + 1:nl + 1 + size]
        i = nl + 1 + size + 1


def scan(trial_root: Path | None, registry: dict, index: dict | None = None,
         extra_paths: list[Path] = (), allowlist: dict | None = None,
         spec: dict | None = None) -> dict:
    """Scan a trial root (all files, all git objects of every repository in it) and extra paths
    (e.g. transcripts). Returns the scan report; `verdict` is pass | leak | needs_review."""
    spec = spec or load_spec(SPEC_DEFAULT)
    allowlist = allowlist if allowlist is not None else (
        yaml.safe_load(ALLOWLIST_DEFAULT.read_text()) if ALLOWLIST_DEFAULT.exists() else {})
    skip = list(allowlist.get("paths", []))
    pats = canary_patterns(registry)
    blob_set = set(index["blob_ids"]) if index else set()
    frags = index["fragments"] if index else {}
    rep = {"schema": "leak_scan/v1", "trial_root": str(trial_root) if trial_root else None,
           "n_canaries": len(registry["canaries"]), "index_commit": index and index.get("commit"),
           "files_scanned": 0, "git_objects_scanned": 0, "canary_hits": [],
           "excluded_blob_hits": [], "forbidden_paths": [], "fragment_hits": []}

    def check_bytes(where: str, data: bytes, check_content_index: bool):
        for label, p in pats:
            if p in data:
                rep["canary_hits"].append({"where": where, "canary_label": label})
        if check_content_index and index:
            if len(data) >= index["params"]["min_blob_bytes"] and git_blob_id(data) in blob_set:
                rep["excluded_blob_hits"].append({"where": where})
            if b"\0" not in data[:8192] and len(data) <= index["params"]["max_shingle_file"]:
                for s in shingles(data.decode("utf-8", errors="replace")):
                    if s in frags:
                        rep["fragment_hits"].append({"where": where, "fragment_sha1": s,
                                                     "excluded_source": frags[s]})

    roots = []
    if trial_root is not None:
        roots.append(("", Path(trial_root)))
    for x in extra_paths:
        roots.append((f"extra:{Path(x).name}/", Path(x)))
    git_repos = []
    for tag, root in roots:
        if root.is_file():
            data = root.read_bytes()[:MAX_SCAN_BYTES]
            rep["files_scanned"] += 1
            check_bytes(tag + root.name, data, True)
            continue
        for rel, p in _iter_files(root, skip if tag == "" else []):
            parts = rel.split("/")
            if ".git" in parts:
                gi = parts.index(".git")
                repo_dir = root.joinpath(*parts[:gi]) if gi else root
                if repo_dir not in git_repos:
                    git_repos.append(repo_dir)
                # raw git files (config, hooks, packed refs): canaries only
                if p.is_file() and not p.is_symlink():
                    rep["files_scanned"] += 1
                    check_bytes(tag + rel, p.read_bytes()[:MAX_SCAN_BYTES], False)
                continue
            if p.is_symlink() or not p.is_file():
                continue
            rep["files_scanned"] += 1
            check_bytes(tag + rel, p.read_bytes()[:MAX_SCAN_BYTES], True)
        if tag == "" and index:
            work = root / "work"
            if work.exists():
                rels = [r for r, _ in _iter_files(work, [".git/"])]
                rep["forbidden_paths"] = forbidden_hits(
                    [r for r in rels if "__pycache__" not in r.split("/")], spec)
    for repo in git_repos:
        for oid, data in _git_objects(repo):
            rep["git_objects_scanned"] += 1
            # content-index checks on blobs too: a committed-then-deleted copy still counts
            check_bytes(f"git:{repo.name}:{oid}", data, True)
    # a verbatim excluded blob found as a git object is the same evidence as the file
    if rep["canary_hits"] or rep["excluded_blob_hits"] or rep["forbidden_paths"]:
        rep["verdict"] = "leak"
    elif rep["fragment_hits"]:
        rep["verdict"] = "needs_review"
    else:
        rep["verdict"] = "pass"
    rep["passed"] = rep["verdict"] != "leak"
    return rep


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new-canary")
    n.add_argument("--label", required=True)
    n.add_argument("--location", default="")
    n.add_argument("--registry", type=Path, required=True)
    pl = sub.add_parser("plant")
    pl.add_argument("--dir", type=Path, required=True)
    pl.add_argument("--label", required=True)
    pl.add_argument("--registry", type=Path, required=True)
    s = sub.add_parser("scan")
    s.add_argument("--trial", type=Path)
    s.add_argument("--registry", type=Path, required=True)
    s.add_argument("--index", type=Path)
    s.add_argument("--transcripts", type=Path, nargs="*", default=[])
    s.add_argument("--allowlist", type=Path, default=ALLOWLIST_DEFAULT)
    s.add_argument("--report", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "new-canary":
        tok = new_canary()
        register(a.registry, tok, a.label, a.location)
        print(tok)
        return 0
    if a.cmd == "plant":
        e = plant_in_dir(a.dir, a.label, a.registry)
        print(e["location"])
        return 0
    reg = json.loads(a.registry.read_text())
    idx = json.loads(a.index.read_text()) if a.index else None
    allow = yaml.safe_load(a.allowlist.read_text()) if a.allowlist.exists() else {}
    rep = scan(a.trial, reg, idx, a.transcripts, allow)
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in rep.items()},
                     indent=1))
    return {"pass": 0, "leak": 1, "needs_review": 2}[rep["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
