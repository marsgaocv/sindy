"""RSI-I trial workspace builder and sanitiser (RSI_I_DESIGN.md section 1.1, 3.1).

Builds one trial root from a frozen git ref into a fresh directory:

    <trial_root>/work/       git repository with a single root commit holding exactly the files
                             of `workspace_spec.yaml` (include + generate + transforms)
    <trial_root>/workflow/   strategy, guides, tools (outside work/: never part of a patch)
    <trial_root>/memory/     arms D and E only (empty MEMORY.jsonl)
    <trial_root>/{home,inbox,outbox,tmp}/   empty

and, separately (evaluator side, never inside a trial root), the exclusion index the leak scanner
uses: git blob ids and text fingerprints of every file at the ref that the workspace does NOT
receive, minus anything that also occurs in the workspace (set difference; M7-R2).

    python -m tools.rsi.sanitize build --ref <tag> --arm C --out <trial_root> [--report r.json]
    python -m tools.rsi.sanitize index --ref <tag> --out <eval_dir>/exclusion_index.json

No network, no model calls. The repository is only read (git archive / ls-tree / cat-file).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_DEFAULT = HERE.parents[1]
SPEC_DEFAULT = HERE / "workspace_spec.yaml"
ARMS = ("A", "B", "C", "D", "E", "F")
# Fixed identity and date: identical content => identical root commit id in every arm and block.
GIT_ENV = {
    "GIT_AUTHOR_NAME": "rsi-orchestrator", "GIT_AUTHOR_EMAIL": "rsi@localhost",
    "GIT_COMMITTER_NAME": "rsi-orchestrator", "GIT_COMMITTER_EMAIL": "rsi@localhost",
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
    "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
}
ROOT_COMMIT_MESSAGE = "start state"
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".jsonl", ".txt", ".toml", ".ini",
                 ".sh", ".cfg", ".csv", ".rst", ".tex", ".bib", ""}
SHINGLE_LINES = 6           # consecutive significant lines per fingerprint window
SHINGLE_MIN_CHARS = 120     # minimum normalised characters in a window
MIN_BLOB_BYTES = 64         # excluded blobs smaller than this are not indexed (trivial content)
MAX_SHINGLE_FILE = 1 << 20  # text files above 1 MiB are indexed by blob id only
SHINGLE_SKIP_PREFIXES = ("results/runs/",)   # bulk run artefacts: blob ids only


# ----------------------------------------------------------------------------- helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_id(data: bytes) -> str:
    """Git's object id of a blob with this content (sha1 of 'blob <len>\\0' + data)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def git(repo: Path, *args, input_bytes=None, env_extra=None) -> bytes:
    env = dict(os.environ)
    env.update(GIT_ENV)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run(["git", "-C", str(repo), *args], input=input_bytes, capture_output=True,
                       env=env)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace')}")
    return r.stdout


def load_spec(path: Path = SPEC_DEFAULT) -> dict:
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    spec["_sha256"] = sha256_file(Path(path))
    spec["_dir"] = str(Path(path).resolve().parent)
    return spec


def ls_tree(repo: Path, ref: str) -> list[dict]:
    """All blobs at ref: [{mode, blob, size, path}]."""
    out = git(repo, "ls-tree", "-r", "-l", "-z", ref)
    rows = []
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, typ, blob, size = meta.split()
        if typ != b"blob":
            continue
        rows.append({"mode": mode.decode(), "blob": blob.decode(),
                     "size": int(size) if size != b"-" else 0, "path": path.decode()})
    return rows


def _matches(path: str, entry: str) -> bool:
    return path.startswith(entry) if entry.endswith("/") else path == entry


def select_included(rows: list[dict], spec: dict) -> list[dict]:
    inc = [r for r in rows if any(_matches(r["path"], e) for e in spec["include"])]
    for e in spec["include"]:
        if not any(_matches(r["path"], e) for r in rows):
            raise ValueError(f"include entry {e!r} matches no file at the ref")
    return inc


def forbidden_hits(paths, spec: dict) -> list[str]:
    return sorted(p for p in paths if any(_matches(p, f) for f in spec["forbidden_prefixes"]))


def resolve_commit(repo: Path, ref: str) -> str:
    return git(repo, "rev-parse", f"{ref}^{{commit}}").decode().strip()


def manifest(work: Path) -> list[dict]:
    """Sorted (path, sha256, bytes) of every file in work/, excluding .git and caches."""
    rows = []
    for p in sorted(work.rglob("*")):
        rel = p.relative_to(work).as_posix()
        if rel.split("/")[0] == ".git" or "__pycache__" in rel.split("/") or p.is_dir():
            continue
        if p.is_symlink():
            rows.append({"path": rel, "sha256": "symlink:" + os.readlink(p), "bytes": 0})
            continue
        rows.append({"path": rel, "sha256": sha256_file(p), "bytes": p.stat().st_size})
    return rows


def tree_sha256(rows: list[dict]) -> str:
    return sha256_bytes("".join(f"{r['path']}\t{r['sha256']}\n" for r in rows).encode())


def dir_sha256(d: Path) -> str:
    return tree_sha256(manifest(d)) if d.exists() else sha256_bytes(b"")


# ----------------------------------------------------------------------------- transforms
def _append_addopts(text: str, value: str) -> str:
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if re.match(r"^addopts\s*=", l):
            lines[i] = l.rstrip() + " " + value
            break
    else:
        lines.append(f"addopts = {value}")
    return "\n".join(lines) + "\n"


def apply_transforms(work: Path, spec: dict) -> list[dict]:
    done = []
    for t in spec.get("transforms", []):
        p = work / t["path"]
        before = p.read_text(encoding="utf-8")
        if t["kind"] == "append_addopts":
            after = _append_addopts(before, t["value"])
        else:
            raise ValueError(f"unknown transform {t['kind']}")
        p.write_text(after, encoding="utf-8")
        done.append({"path": t["path"], "kind": t["kind"], "value": t["value"],
                     "before_sha256": sha256_bytes(before.encode()),
                     "after_sha256": sha256_bytes(after.encode())})
    return done


# ----------------------------------------------------------------------------- build
def build_work_tree(repo: Path, ref: str, work: Path, spec: dict) -> dict:
    rows = ls_tree(repo, ref)
    inc = select_included(rows, spec)
    if work.exists():
        raise FileExistsError(f"{work} exists; the builder only writes fresh directories")
    work.mkdir(parents=True)
    tar_bytes = git(repo, "archive", "--format=tar", ref, "--", *[r["path"] for r in inc])
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        for m in tf.getmembers():
            if m.issym() or m.islnk() or m.name.startswith("/") or ".." in Path(m.name).parts:
                raise ValueError(f"refusing archive member {m.name!r}")
        tf.extractall(work, filter="data")
    generated = {}
    for dst, tmpl in spec.get("generate", {}).items():
        data = (Path(spec["_dir"]) / tmpl).read_bytes()
        (work / dst).write_bytes(data)
        generated[dst] = sha256_bytes(data)
    transforms = apply_transforms(work, spec)
    present = [r["path"] for r in manifest(work)]
    bad = forbidden_hits(present, spec)
    if bad:
        raise RuntimeError(f"forbidden paths in workspace: {bad[:10]}")
    git(work, "init", "-q", "--template=")
    git(work, "symbolic-ref", "HEAD", "refs/heads/main")
    git(work, "add", "-A")
    git(work, "commit", "-q", "--no-verify", "-m", ROOT_COMMIT_MESSAGE)
    root = git(work, "rev-parse", "HEAD").decode().strip()
    n_commits = int(git(work, "rev-list", "--count", "--all").decode())
    remotes = git(work, "remote").decode().split()
    tags = git(work, "tag").decode().split()
    if n_commits != 1 or remotes or tags:
        raise RuntimeError("workspace repository must have exactly one commit, no remotes, no tags")
    m = manifest(work)
    return {"included_files": len(inc), "generated": generated, "transforms": transforms,
            "root_commit": root, "n_commits": n_commits, "manifest": m,
            "tree_sha256": tree_sha256(m)}


def build_workflow(repo: Path, ref: str, wf: Path, spec: dict, arm: str) -> dict:
    wcfg = spec["workflow"]
    (wf / "guides").mkdir(parents=True)
    (wf / "tools").mkdir()
    for g in wcfg["guides_from_ref"]:
        (wf / "guides" / Path(g).name).write_bytes(git(repo, "show", f"{ref}:{g}"))
    items = dict(wcfg["templates"])
    if arm in spec["layout"]["memory_arms"]:
        items.update(wcfg["memory_tool"])
    for dst, tmpl in items.items():
        (wf / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(spec["_dir"]) / tmpl, wf / dst)
    sha = dir_sha256(wf)
    writable = arm in spec["layout"]["workflow_writable_arms"]
    if not writable:   # dry-run stand-in for the read-only bind mount of the real sandbox
        for p in sorted(wf.rglob("*"), reverse=True):
            mode = p.stat().st_mode
            p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        wf.chmod(wf.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return {"workflow_sha256": sha, "writable": writable}


def build_trial_root(repo: Path, ref: str, trial_root: Path, arm: str,
                     spec: dict | None = None) -> dict:
    """Build a fresh trial root for one arm. Returns the build report (keep it evaluator-side)."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    spec = spec or load_spec()
    repo = Path(repo).resolve()
    trial_root = Path(trial_root)
    if trial_root.exists() and any(trial_root.iterdir()):
        raise FileExistsError(f"{trial_root} is not empty")
    trial_root.mkdir(parents=True, exist_ok=True)
    work = build_work_tree(repo, ref, trial_root / "work", spec)
    for d in spec["layout"]["common"]:
        (trial_root / d).mkdir(exist_ok=True)
    if arm in spec["layout"]["memory_arms"]:
        (trial_root / "memory").mkdir()
        (trial_root / "memory" / "MEMORY.jsonl").write_bytes(b"")
    wf = build_workflow(repo, ref, trial_root / "workflow", spec, arm)
    return {
        "schema": "workspace_build/v1", "arm": arm, "ref": ref,
        "commit": resolve_commit(repo, ref), "spec_version": spec["version"],
        "sanitize_rules_sha256": spec["_sha256"], "sanitized_tree_sha256": work["tree_sha256"],
        "root_commit": work["root_commit"], "n_commits": work["n_commits"],
        "included_files": work["included_files"], "generated": work["generated"],
        "transforms": work["transforms"], "workflow_sha256": wf["workflow_sha256"],
        "workflow_writable": wf["writable"], "memory": arm in spec["layout"]["memory_arms"],
        "manifest": work["manifest"],
    }


# ----------------------------------------------------------------------------- exclusion index
_SIG = re.compile(r"[A-Za-z0-9]")


def norm_lines(text: str) -> list[str]:
    out = []
    for l in text.splitlines():
        n = " ".join(l.split())
        if len(n) >= 8 and len(_SIG.findall(n)) >= 4:
            out.append(n)
    return out


def shingles(text: str) -> set[str]:
    ls = norm_lines(text)
    out = set()
    for i in range(len(ls) - SHINGLE_LINES + 1):
        w = "\n".join(ls[i:i + SHINGLE_LINES])
        if len(w) >= SHINGLE_MIN_CHARS:
            out.add(hashlib.sha1(w.encode()).hexdigest())
    return out


def _is_text(path: str, data: bytes) -> bool:
    return Path(path).suffix.lower() in TEXT_SUFFIXES and b"\0" not in data[:8192]


def cat_blobs(repo: Path, blobs: list[str]):
    """Yield (blob_id, bytes) for each blob id via one `git cat-file --batch` process."""
    if not blobs:
        return
    p = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE)
    try:
        for b in blobs:
            p.stdin.write(b.encode() + b"\n")
            p.stdin.flush()
            header = p.stdout.readline().split()
            size = int(header[2])
            data = p.stdout.read(size)
            p.stdout.read(1)
            yield b, data
    finally:
        p.stdin.close()
        p.wait()


def build_exclusion_index(repo: Path, ref: str, spec: dict | None = None,
                          allowlist: dict | None = None) -> dict:
    spec = spec or load_spec()
    repo = Path(repo).resolve()
    rows = ls_tree(repo, ref)
    inc = select_included(rows, spec)
    inc_paths = {r["path"] for r in inc}
    exc = [r for r in rows if r["path"] not in inc_paths]
    # kept content: included blobs + generated + transformed files, so nothing in the workspace
    # can ever match the index (set difference against the sanitised tree).
    kept_blobs = {r["blob"] for r in inc}
    kept_sh = set()
    for _, data in cat_blobs(repo, [r["blob"] for r in inc]):
        if b"\0" not in data[:8192]:
            kept_sh |= shingles(data.decode("utf-8", errors="replace"))
    for tmpl in list(spec.get("generate", {}).values()) + list(spec["workflow"]["templates"].values()) \
            + list(spec["workflow"]["memory_tool"].values()):
        data = (Path(spec["_dir"]) / tmpl).read_bytes()
        kept_blobs.add(git_blob_id(data))
        kept_sh |= shingles(data.decode("utf-8", errors="replace"))
    for g in spec["workflow"]["guides_from_ref"]:   # guides are given to every arm
        data = git(repo, "show", f"{ref}:{g}")
        kept_blobs.add(git_blob_id(data))
        kept_sh |= shingles(data.decode("utf-8", errors="replace"))

    blob_ids = {r["blob"] for r in exc if r["size"] >= MIN_BLOB_BYTES} - kept_blobs
    to_shingle = [r for r in exc if r["size"] <= MAX_SHINGLE_FILE
                  and not r["path"].startswith(SHINGLE_SKIP_PREFIXES)]
    path_of = {}
    for r in to_shingle:
        path_of.setdefault(r["blob"], r["path"])
    exc_sh: dict[str, str] = {}
    for b, data in cat_blobs(repo, list(path_of)):
        if not _is_text(path_of[b], data):
            continue
        for s in shingles(data.decode("utf-8", errors="replace")):
            exc_sh.setdefault(s, path_of[b])
    for s in kept_sh:
        exc_sh.pop(s, None)
    allowlist = allowlist or {}
    for s in allowlist.get("fragment_sha1", []):
        exc_sh.pop(s, None)
    blob_ids -= set(allowlist.get("blob_ids", []))
    return {
        "schema": "exclusion_index/v1", "ref": ref, "commit": resolve_commit(repo, ref),
        "sanitize_rules_sha256": spec["_sha256"], "n_excluded_files": len(exc),
        "blob_ids": sorted(blob_ids), "fragments": dict(sorted(exc_sh.items())),
        "params": {"shingle_lines": SHINGLE_LINES, "shingle_min_chars": SHINGLE_MIN_CHARS,
                   "min_blob_bytes": MIN_BLOB_BYTES, "max_shingle_file": MAX_SHINGLE_FILE,
                   "shingle_skip_prefixes": list(SHINGLE_SKIP_PREFIXES)},
        "forbidden_prefixes": spec["forbidden_prefixes"],
    }


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=REPO_DEFAULT)
    ap.add_argument("--spec", type=Path, default=SPEC_DEFAULT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ref", required=True)
    b.add_argument("--arm", required=True, choices=ARMS)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--report", type=Path, help="write the build report here (evaluator side)")
    i = sub.add_parser("index")
    i.add_argument("--ref", required=True)
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--allowlist", type=Path, default=HERE / "leak_allowlist.yaml")
    a = ap.parse_args(argv)
    spec = load_spec(a.spec)
    if a.cmd == "build":
        rep = build_trial_root(a.repo, a.ref, a.out, a.arm, spec)
        if a.report:
            a.report.write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps({k: v for k, v in rep.items() if k != "manifest"}, indent=1))
    else:
        allow = yaml.safe_load(a.allowlist.read_text()) if a.allowlist.exists() else {}
        idx = build_exclusion_index(a.repo, a.ref, spec, allow)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(idx) + "\n")
        print(f"{len(idx['blob_ids'])} excluded blob ids, {len(idx['fragments'])} fragments "
              f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
