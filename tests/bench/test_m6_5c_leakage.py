"""M6.5c (M6-R9 follow-up): under `observed_test` no clean state array may reach a file the
adapter process can read.

The adapter runs in the case work directory and is handed `input.a<k>.json` (case + spec) and
the artifacts directory (fit.npz, query.npz, spec.json). For every case of the frozen
m6c-pilot-v1 protocol with observation noise (noise 0 makes observed == clean by design), the
evaluator's prepare() is run into a temporary directory, the clean data are regenerated, and
every array of every adapter-visible .npz is compared row by row (exact bytes of each state
vector) with every clean array: clean_train/valid/test states, their derivatives, and the
clean initial states. A positive control shows that the detector finds the leak of the
non-observed_test layout (x_query, x0)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
sys.path.insert(0, str(ROOT))
from sindy_bench import evaluate, systems  # noqa: E402
from harness import runs  # noqa: E402

PROTOCOL = ROOT / "experiments" / "m6c-pilot-v1.yaml"


def _clean_rows(case):
    """{row bytes: name} of every clean state / derivative vector of the case's data."""
    p = case["params"]
    data = systems.generate(case["system"], case["seed"], p.get("system", {}))
    rows = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray) and (k.startswith("clean_") or k.startswith("dx_")):
            a = np.ascontiguousarray(v, dtype=np.float64)
            for r in a.reshape(-1, a.shape[-1]):
                rows[r.tobytes()] = k
    return rows, data


def _leaks(artifact_dir, clean_rows, dim):
    """(file, key, clean array) for every adapter-visible array containing a clean row."""
    found = []
    for f in sorted(Path(artifact_dir).rglob("*.npz")):
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            a = z[k]
            if a.dtype.kind != "f" or a.ndim == 0 or a.shape[-1] != dim:
                continue
            a = np.ascontiguousarray(a, dtype=np.float64).reshape(-1, dim)
            hit = {clean_rows[r.tobytes()] for r in a if r.tobytes() in clean_rows}
            if hit:
                found.append((f.name, k, sorted(hit)))
    return found


def _noisy_cases():
    p = runs.load_protocol(PROTOCOL)
    assert p["params"]["observed_test"] is True and p["purpose"] == "development"
    cases = [c for c in runs.expand_cases(p) if c["params"]["system"].get("noise", 0) > 0]
    # one case per (system, preset, noise): the layout does not depend on the seed
    seen, out = set(), []
    for c in cases:
        k = (c["system"], c["grid"]["preset"], c["grid"]["system.noise"])
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


CASES = _noisy_cases()


@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_observed_test_writes_no_clean_state_for_the_adapter(case, tmp_path):
    case = {**case, "task_key": "k"}
    work = tmp_path / "work"
    prep = evaluate.prepare(json.loads(json.dumps(case)), work / "artifacts")
    # what the harness hands the adapter besides the artifacts (harness/runs.py)
    (work / "input.a1.json").write_text(json.dumps({"case": case, "spec": prep["spec"]}))
    q = np.load(work / "artifacts" / "query.npz")
    assert "x_query" not in q.files and "x0" not in q.files
    assert "obs_forecast" in q.files
    dim = systems.REGISTRY[case["system"]].dim
    rows, data = _clean_rows(case)
    assert _leaks(work, rows, dim) == []
    # the scorer still has the clean futures, in memory only
    np.testing.assert_array_equal(prep["evaluator"]["clean_test"], data["clean_test"][1::2])
    for f in work.rglob("*.json"):              # no arrays smuggled into JSON either
        assert len(f.read_bytes()) < 100_000, f


def test_detector_finds_the_old_layout():
    """Positive control: the same case without observed_test writes x_query and x0 (clean),
    and the detector reports both."""
    import tempfile
    case = {**CASES[0], "task_key": "k"}
    case = json.loads(json.dumps(case))
    case["params"].pop("observed_test")
    with tempfile.TemporaryDirectory() as d:
        evaluate.prepare(case, Path(d) / "artifacts")
        rows, _ = _clean_rows(case)
        hits = {k for _, k, _ in _leaks(d, rows, systems.REGISTRY[case["system"]].dim)}
    assert {"x_query", "x0"} <= hits


def test_observed_test_refused_for_pde_cases(tmp_path):
    """prepare_pde writes the clean test field as x_query (derivative-level scoring); an
    observed_test PDE case is refused before any data are generated or written."""
    case = {"system": "burgers_pde", "task": "discovery", "seed": 1, "task_key": "k",
            "dtype": "float64", "params": {"observed_test": True, "method": {}}}
    assert systems.REGISTRY[case["system"]].kind == "pde"
    with pytest.raises(ValueError, match="observed_test is not supported for PDE"):
        evaluate.prepare(case, tmp_path / "a")
    assert not (tmp_path / "a").exists()
