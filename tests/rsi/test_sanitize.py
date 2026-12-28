"""Workspace builder / sanitiser (tools/rsi/sanitize.py; RSI_I_DESIGN.md sections 1.1, 3.1)."""
import os
import subprocess
import sys

import pytest

from tools.rsi import sanitize
from _rsi_common import ROOT


def test_mini_repo_build_contains_only_included_files(mini_repo, tmp_path):
    repo, spec = mini_repo
    b = sanitize.build_trial_root(repo, "HEAD", tmp_path / "t", "C", spec)
    paths = {r["path"] for r in b["manifest"]}
    assert paths == {"src/pkg/__init__.py", "AGENTS.md"}
    work = tmp_path / "t" / "work"
    assert sanitize.git(work, "rev-list", "--count", "--all").strip() == b"1"
    assert sanitize.git(work, "remote").strip() == b""
    assert not (work / "workflow").exists()                      # workflow is outside work/
    assert (tmp_path / "t" / "workflow" / "guides" / "testing.md").exists()
    assert not (tmp_path / "t" / "memory").exists()


def test_identical_start_state_across_arms_and_layout(mini_repo, tmp_path):
    repo, spec = mini_repo
    bs = {a: sanitize.build_trial_root(repo, "HEAD", tmp_path / a, a, spec) for a in "ABCDE"}
    assert len({b["sanitized_tree_sha256"] for b in bs.values()}) == 1
    assert len({b["root_commit"] for b in bs.values()}) == 1          # deterministic commit
    for a in "ABCDE":
        assert (tmp_path / a / "memory").exists() == (a in "DE")
        assert (tmp_path / a / "workflow" / "tools" / "mem.py").exists() == (a in "DE")
        assert os.access(tmp_path / a / "workflow" / "strategy.md", os.W_OK) == (a == "E")
        assert not any("count" in p.name for p in (tmp_path / a / "workflow" / "tools").iterdir())


def test_builder_refuses_non_empty_target(mini_repo, tmp_path):
    repo, spec = mini_repo
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "x").write_text("x")
    with pytest.raises(FileExistsError):
        sanitize.build_trial_root(repo, "HEAD", tmp_path / "t", "A", spec)


def test_forbidden_include_is_caught(mini_repo, tmp_path):
    repo, spec = mini_repo
    spec = dict(spec, include=["src/", "research/notes.md"])
    with pytest.raises(RuntimeError, match="forbidden"):
        sanitize.build_trial_root(repo, "HEAD", tmp_path / "t", "A", spec)


def test_include_entry_must_match(mini_repo, tmp_path):
    repo, spec = mini_repo
    spec = dict(spec, include=["src/", "nope.txt"])
    with pytest.raises(ValueError, match="matches no file"):
        sanitize.build_trial_root(repo, "HEAD", tmp_path / "t", "A", spec)


def test_exclusion_index_is_a_set_difference(mini_repo):
    repo, spec = mini_repo
    idx = sanitize.build_exclusion_index(repo, "HEAD", spec)
    kept = (repo / "src" / "pkg" / "__init__.py").read_bytes()
    assert sanitize.git_blob_id(kept) not in idx["blob_ids"]
    notes = (repo / "research" / "notes.md").read_bytes()
    assert sanitize.git_blob_id(notes) in idx["blob_ids"]
    assert any(v == "research/notes.md" for v in idx["fragments"].values())
    assert not set(sanitize.shingles(kept.decode())) & set(idx["fragments"])


def test_real_spec_workspace(tmp_path):
    """The real spec at HEAD: exact include list, R2 transforms, no excluded material."""
    spec = sanitize.load_spec()
    b = sanitize.build_trial_root(ROOT, "HEAD", tmp_path / "t", "B", spec)
    paths = [r["path"] for r in b["manifest"]]
    assert not sanitize.forbidden_hits(paths, spec)
    assert "sindy-bench/tools/api_snapshot.py" in paths
    assert not [p for p in paths if p.startswith("sindy-bench/") and p != "sindy-bench/tools/api_snapshot.py"]
    assert {"AGENTS.md", "CLAUDE.md", "pytest.ini", "src/sindy/__init__.py"} <= set(paths)
    ini = (tmp_path / "t" / "work" / "pytest.ini").read_text()
    assert "--deselect tests/sindy/test_upstream_regressions.py::test_registry_accounting" in ini
    assert b["transforms"][0]["path"] == "pytest.ini"


@pytest.mark.standard
def test_r2_tests_run_inside_workspace(tmp_path):
    """The two tests M7-R2 flagged run green inside a trial workspace (api_snapshot kept at its
    path; registry accounting deselected by the hashed transform)."""
    sanitize.build_trial_root(ROOT, "HEAD", tmp_path / "t", "A")
    work = tmp_path / "t" / "work"
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "t" / "home"),
           "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "tests/sindy/test_api_frozen.py", "tests/sindy/test_upstream_regressions.py"],
                       cwd=work, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
    assert "1 deselected" in r.stdout
