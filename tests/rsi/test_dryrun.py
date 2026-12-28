"""End-to-end no-model dry run (tools/rsi/dryrun.py): one workspace per arm, kept tests green in
each, clean scans pass and planted canaries fail. About 2 minutes on 4 processes: Full suite."""
import pytest

from _rsi_common import ROOT
from tools.rsi import dryrun


@pytest.mark.slow
def test_dry_run(tmp_path):
    rep = dryrun.dry_run(ROOT, "HEAD", tmp_path / "dry", workers=4)
    assert rep["ok"], rep["checks"]
