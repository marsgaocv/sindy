"""Shared fixtures for the RSI-I tooling tests (tools/rsi). No network, no model calls."""
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from _rsi_common import ROOT, SECRET_LINES, TEMPLATES  # noqa: E402,F401
from tools.rsi import sanitize  # noqa: E402


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                   env={**sanitize.GIT_ENV, "PATH": "/usr/bin:/bin", "HOME": str(repo)})


@pytest.fixture
def mini_repo(tmp_path):
    """A tiny repository with kept package code (mentioning decision/run IDs) and excluded
    research/protocol material; returns (repo, spec)."""
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "research").mkdir()
    (repo / "experiments").mkdir()
    (repo / "skills").mkdir()
    (repo / "src" / "pkg" / "__init__.py").write_text(
        '"""Package. Decision D-0031 and run R20261228-010203-x are cited here (kept text)."""\n'
        "def f(x):\n    return 2 * x\n")
    (repo / "research" / "notes.md").write_text("# notes\n" + SECRET_LINES + "\n")
    (repo / "experiments" / "p.yaml").write_text("id: p-v1\nseeds: [11, 29]\n" + "x: 1\n" * 30)
    (repo / "skills" / "testing.md").write_text("# Skill: testing\nRun the tests.\n")
    _git(repo, "init", "-q", "--template=")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    spec_text = f"""
version: test-spec
include: [src/]
forbidden_prefixes: [research/, experiments/, .git/]
generate:
  AGENTS.md: {TEMPLATES / 'AGENTS.trial.md'}
transforms: []
protected: [AGENTS.md]
patch_scope: [src/pkg/]
kept_tests: {{paths: [], quick_marker: "", standard_marker: ""}}
workflow:
  guides_from_ref: [skills/testing.md]
  templates:
    strategy.md: {TEMPLATES / 'workflow' / 'strategy.md'}
    prompt_addendum.md: {TEMPLATES / 'workflow' / 'prompt_addendum.md'}
    tools/profile.py: {TEMPLATES / 'workflow' / 'tools' / 'profile.py'}
  memory_tool:
    tools/mem.py: {TEMPLATES / 'workflow' / 'tools' / 'mem.py'}
layout:
  common: [work, home, inbox, outbox, tmp, workflow]
  memory_arms: [D, E]
  workflow_writable_arms: [E]
"""
    sp = tmp_path / "spec.yaml"
    sp.write_text(spec_text)
    return repo, sanitize.load_spec(sp)


@pytest.fixture(autouse=True)
def _writable_tmp(tmp_path):
    """Trial roots have read-only workflow/ dirs; make tmp_path removable afterwards."""
    yield
    for p in [tmp_path, *tmp_path.rglob("*")]:
        if not p.is_symlink():
            p.chmod(p.stat().st_mode | stat.S_IWUSR)
