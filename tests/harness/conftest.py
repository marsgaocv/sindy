import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def h(tmp_path):
    """Run ./h with an isolated runs dir and journal; returns (runner, runs_dir, log_path)."""
    runs = tmp_path / "runs"
    log = tmp_path / "EXPERIMENT_LOG.jsonl"
    env = {**os.environ, "SINDY_RUNS_DIR": str(runs), "SINDY_GLOBAL_LOG": str(log)}

    def run(*args, popen=False, **kw):
        cmd = [str(ROOT / "h"), *args]
        if popen:
            return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, **kw)
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, **kw)

    run.runs, run.log, run.env = runs, log, env
    return run


def read_jsonl(p):
    p = Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def only_run(runs_dir):
    ds = [d for d in Path(runs_dir).glob("R*") if d.is_dir()]
    assert len(ds) == 1, ds
    return ds[0]
