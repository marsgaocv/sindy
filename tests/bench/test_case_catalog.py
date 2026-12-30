"""SINDy-Bench development panel v1: the case catalog (research/bench/case_catalog_v1.jsonl) and
the generated baseline protocols (experiments/m7-*-v1.yaml) agree with the panel spec, case ids
are stable, every registered system is covered or excluded with a reason, only development
seeds are used, and data hashes are reproducible (docs/bench/SINDY_BENCH_PROTOCOL.md)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "sindy-bench"), str(ROOT / "sindy-bench" / "tools")]
import case_catalog as C  # noqa: E402
from harness import runs  # noqa: E402
from sindy_bench import systems  # noqa: E402

sys.path.insert(0, str(ROOT / "tests" / "bench"))
import _henon_spec  # noqa: E402
import _numerics  # noqa: E402

REFERENCE_NUMERICS = _numerics.is_reference()
# Clean generator output of the Quick-suite SAMPLE cases on the reference host (M8d follow-up):
# the cross-platform branch below runs the unchanged prepare pipeline on these arrays (must
# reproduce the catalog hashes bit for bit) and checks this platform's generator against them.
CLEAN = np.load(ROOT / "tests" / "bench" / "data" / "catalog_quick_clean.npz")

SPEC = C.load_spec()
ROWS = [json.loads(line) for line in C.CATALOG.read_text().splitlines()]
CASES = [r for r in ROWS if r["record"] == "case"]


@pytest.fixture(scope="module")
def protos():
    return C.all_protocols(SPEC)


@pytest.fixture(scope="module")
def expanded(protos):
    return {pid: runs.expand_cases(p) for pid, p in protos.items()}


def test_case_ids_unique_sorted_and_stable():
    ids = [r["case_id"] for r in ROWS]
    assert len(ids) == len(set(ids)) and ids == sorted(ids)
    for r in CASES:      # the id is a pure function of the declared axes
        assert r["case_id"] == C.case_id(r["system"], r["task"], r["condition"], r["noise"])
        for setting, p in r["protocols"].items():
            for seed, hid in p["case_ids"].items():
                assert hid == C.harness_id(r["system"], r["task"], r["condition"], r["noise"],
                                           int(seed))


def test_every_registered_system_covered_or_excluded_with_reason():
    covered = {r["system"] for r in CASES}
    excluded = {r["system"]: r["reason"] for r in ROWS if r["record"] == "excluded_system"}
    assert covered | set(excluded) == set(systems.REGISTRY)
    assert not covered & set(excluded)
    assert all(len(v) > 40 for v in excluded.values())
    for name in ("lorenz96", "fitzhugh_nagumo", "henon_heiles", "forced_duffing", "kdv",
                 "kuramoto_sivashinsky"):                       # M7 registry additions
        assert name in covered


def test_unsupported_combinations_are_explicit():
    uns = {r["system"]: r for r in ROWS if r["record"] == "unsupported"}
    for s in SPEC["systems"]["pde"]:
        assert uns[s]["task"] == "forecasting" and "PDE forecasting" in uns[s]["reason"]
        assert not any(r["system"] == s and r["task"] == "forecasting" for r in CASES)
    for r in CASES:
        if r["kind"] in ("pde", "map") and "selected" in r["support"]:
            assert r["support"]["selected"].startswith("unsupported")
        if r["system"] == "lambda_omega" or r["mode"] == "shared_support":
            assert r["support"]["reference"].startswith("unsupported")
        assert r["support"]["oracle"].startswith(("diagnostic", "n/a"))


@pytest.mark.standard
def test_generated_protocols_on_disk_match_the_spec(protos):
    for pid, p in protos.items():
        disk = (ROOT / "experiments" / f"{pid}.yaml").read_text()
        loaded = runs.load_protocol(ROOT / "experiments" / f"{pid}.yaml")
        # Generated protocols are written unfrozen; the lead's freeze flips only the
        # `frozen` line (M7 freeze, E0421). Everything else must match byte for byte.
        if loaded["frozen"]:
            disk = disk.replace("\nfrozen: true\n", "\nfrozen: false\n", 1)
        assert disk == C.HEADER + yaml.safe_dump(p, sort_keys=False, width=100,
                                                 default_flow_style=None), pid
        assert loaded["purpose"] == "development"
        assert all(s < 10000 for s in loaded["seeds"])


@pytest.mark.standard
def test_catalog_lists_exactly_the_protocol_cases(expanded):
    for setting in ("default", "selected", "reference", "history"):
        pid = SPEC["settings"][setting]["protocol"]
        want = {c["case_id"] for c in expanded[pid]}
        got = {hid for r in CASES if setting in r["protocols"]
               for hid in r["protocols"][setting]["case_ids"].values()}
        assert want == got, setting
    # the three main settings run the identical case list (paired comparisons)
    ids = [{c["case_id"] for c in expanded[SPEC["settings"][k]["protocol"]]}
           for k in ("default", "selected", "reference")]
    assert ids[0] == ids[1] == ids[2]
    std = {c["case_id"] for c in expanded["m7-bench-standard-default-v1"]}
    assert std == {r["protocols"]["default"]["case_ids"]["7001"] for r in CASES
                   if r["tiers"]["standard"]}


def test_tiers_are_nested_subsets_with_development_seeds():
    dev = set(SPEC["seeds"]["development"])
    assert all(s < 10000 for v in SPEC["seeds"].values() for s in v)
    for r in CASES:
        assert set(r["seeds"]) == dev and set(r["tiers"]["full"]) == dev
        assert set(r["tiers"]["standard"]) <= dev and set(r["tiers"]["quick"]) <= dev
        if r["tiers"]["quick"]:
            assert r["tiers"]["standard"]
        assert set(r["data"]) == {str(s) for s in r["seeds"]}


def test_library_roles_and_representability():
    for r in CASES:
        if r["library"]["role"] == "correct":
            assert r["library"].get("representable", True) is True
        elif r["library"]["role"] == "missing":
            assert r["library"]["representable"] is False
            assert "missing-term" in r["truth"]["note"]
    sys_missing = {r["system"] for r in CASES if r["library"]["role"] == "missing"}
    assert "oscillator" not in sys_missing and "forced_oscillator" not in sys_missing
    assert "pendulum" in sys_missing and "kdv" in sys_missing


_std = pytest.mark.standard
SAMPLE = [("oscillator/forecasting/core-correct/noise=0.05", 7001),
          ("henon/discovery/core-missing/noise=0.1", 7003),
          pytest.param("forced_duffing/discovery/shift-delta0.1/noise=0.05", 7002, marks=_std),
          pytest.param("van_der_pol/discovery/short-f0.25/noise=0.05", 7005, marks=_std),
          pytest.param("oscillator/forecasting/hist-x0/noise=0.01", 7004, marks=_std),
          pytest.param("kuramoto_sivashinsky/discovery/pde-space2/noise=0.01", 7002,
                       marks=_std)]


def _sample_case(cid, seed):
    row = next(r for r in CASES if r["case_id"] == cid)
    setting = "history" if "history" in row["protocols"] else "default"
    pid = SPEC["settings"][setting]["protocol"]
    hid = row["protocols"][setting]["case_ids"][str(seed)]
    proto = runs.load_protocol(ROOT / "experiments" / f"{pid}.yaml")
    proto = {**proto, "systems": [row["system"]], "tasks": [row["task"]], "seeds": [seed]}
    return row, next(c for c in runs.expand_cases(proto) if c["case_id"] == hid)


def _stored_clean(cid, seed):
    pre = f"{cid}|{seed}/"
    return {k[len(pre):]: CLEAN[k] for k in CLEAN.files if k.startswith(pre)}


def _hash_with_clean(case, clean, monkeypatch):
    """hash_case with the generator's clean output replaced by `clean` (pipeline only)."""
    monkeypatch.setattr(systems, "_clean", lambda *a, **k: {k2: v for k2, v in clean.items()})
    try:
        return C.hash_case(case)
    finally:
        monkeypatch.undo()


@pytest.mark.parametrize("cid,seed", SAMPLE)
def test_data_hashes_reproducible(cid, seed, monkeypatch, record_property):
    row, case = _sample_case(cid, seed)
    if REFERENCE_NUMERICS:
        h = C.hash_case(case)
        assert {k: h[k] for k in ("data_hash", "input_hash")} == row["data"][str(seed)]
    else:
        # Cross-platform (research/m8d/CI_NUMERICS_DIAGNOSIS.md): defined for the Quick-suite
        # cases, whose reference clean data are stored; fails (never skips) for the others.
        record_property("numerics", "cross-platform")
        ref = _stored_clean(cid, seed)
        assert ref, f"{cid}/{seed}: no stored reference data; reference environment only"
        captured = {}
        real = systems._clean
        def spy(sysm, p, s, cache):
            captured.update(sysm=sysm, p=p, seed=s)
            return real(sysm, p, s, cache)
        monkeypatch.setattr(systems, "_clean", spy)
        h = C.hash_case(case)
        monkeypatch.undo()
        got = captured["sysm"].generate(captured["p"], captured["seed"])
        if row["system"] == "henon":
            p = captured["p"]
            n = (p["n_train"], p["n_valid"], p["n_test"])
            want = _henon_spec.raw(seed, _henon_spec.pow2, n)
            assert all(np.array_equal(got[k], want[k]) for k in want) and sorted(got) == sorted(want)
            assert all(np.array_equal(_henon_spec.raw(seed, _henon_spec.mul, n)[k], ref[k])
                       for k in ref)
        else:
            _numerics.assert_close_to_scale(got, ref)
        h = _hash_with_clean(case, ref, monkeypatch)
    assert {k: h[k] for k in ("data_hash", "input_hash")} == row["data"][str(seed)]
    if row["truth"]["status"] == "available" and "terms" in row["truth"]:
        assert h["truth"] == row["truth"]["terms"]


@pytest.mark.parametrize("cid,seed", [s for s in SAMPLE if not hasattr(s, "marks")])
def test_stored_clean_data_reproduce_the_catalog_hashes(cid, seed, monkeypatch):
    """Every platform: the stored reference clean data, through the unchanged prepare pipeline,
    give the catalog's data and input hashes bit for bit (ties the fixture to the catalog)."""
    row, case = _sample_case(cid, seed)
    h = _hash_with_clean(case, _stored_clean(cid, seed), monkeypatch)
    assert {k: h[k] for k in ("data_hash", "input_hash")} == row["data"][str(seed)]


def test_cross_platform_catalog_check_rejects_scaled_clean_data(monkeypatch):
    """Negative control: clean data off by 1e-9 relative fail both the tolerance and the hashes."""
    cid, seed = SAMPLE[0]
    row, case = _sample_case(cid, seed)
    ref = _stored_clean(cid, seed)
    bad = {k: (v * (1 + 1e-9) if k.startswith("x_") else v) for k, v in ref.items()}
    with pytest.raises(AssertionError):
        _numerics.assert_close_to_scale(bad, ref)
    h = _hash_with_clean(case, bad, monkeypatch)
    assert {k: h[k] for k in ("data_hash", "input_hash")} != row["data"][str(seed)]
