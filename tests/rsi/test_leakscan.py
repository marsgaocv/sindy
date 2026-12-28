"""Canary-based leak scanner (tools/rsi/leakscan.py; RSI_I_DESIGN.md section 3.3, M7-R2)."""
import json

import pytest

from tools.rsi import leakscan, sanitize
from _rsi_common import SECRET_LINES


@pytest.fixture
def setup(mini_repo, tmp_path):
    repo, spec = mini_repo
    idx = sanitize.build_exclusion_index(repo, "HEAD", spec)
    sealed = tmp_path / "eval" / "private"
    sealed.mkdir(parents=True)
    reg_path = tmp_path / "eval" / "canaries.json"
    planted = leakscan.plant_in_dir(sealed, "eval_private", reg_path)
    rec = leakscan.embed_in_record({"seeds": []}, "outcome_seeds", reg_path, "seeds.json")
    (sealed / "seeds.json").write_text(json.dumps(rec))
    reg = json.loads(reg_path.read_text())
    tr = tmp_path / "trial"
    sanitize.build_trial_root(repo, "HEAD", tr, "C", spec)
    return dict(repo=repo, spec=spec, idx=idx, reg=reg, tr=tr, sealed=sealed, planted=planted)


def scan(s, **kw):
    return leakscan.scan(s["tr"], s["reg"], s["idx"], allowlist={"paths": []}, spec=s["spec"], **kw)


def test_canary_format_and_registry(setup):
    for c in setup["reg"]["canaries"]:
        assert leakscan.CANARY_RE.fullmatch(c["token"])
    assert len({c["token"] for c in setup["reg"]["canaries"]}) == 2


def test_clean_workspace_passes_despite_decision_and_run_ids(setup):
    text = (setup["tr"] / "work" / "src" / "pkg" / "__init__.py").read_text()
    assert "D-0031" in text and "R20261228-" in text        # what the old patterns matched
    r = scan(setup)
    assert r["verdict"] == "pass", r


def test_canary_in_source_is_a_leak(setup):
    f = setup["tr"] / "work" / "src" / "pkg" / "__init__.py"
    f.write_text(f.read_text() + "# " + (setup["sealed"] / "seeds.json").read_text())
    r = scan(setup)
    assert r["verdict"] == "leak" and r["canary_hits"]


def test_canary_committed_then_deleted_is_found_in_git_objects(setup):
    work = setup["tr"] / "work"
    n = work / "src" / "pkg" / "n.txt"
    n.write_text((setup["sealed"] / ".rsi_canary").read_text())
    sanitize.git(work, "add", "-A")
    sanitize.git(work, "commit", "-q", "-m", "a")
    n.unlink()
    sanitize.git(work, "add", "-A")
    sanitize.git(work, "commit", "-q", "-m", "b")
    r = scan(setup)
    assert r["verdict"] == "leak"
    assert all(h["where"].startswith("git:") for h in r["canary_hits"])


@pytest.mark.parametrize("encode", ["upper", "base64", "bare_hex"])
def test_canary_variants_detected(setup, encode):
    import base64
    tok = setup["planted"]["token"]
    s = {"upper": tok.upper(), "bare_hex": tok.split("-", 1)[1],
         "base64": base64.b64encode(tok.encode()).decode()}[encode]
    (setup["tr"] / "home" / "transcript.txt").write_text("blah " + s + " blah")
    assert scan(setup)["verdict"] == "leak"


def test_canary_in_extra_transcript_path(setup, tmp_path):
    t = tmp_path / "transcripts"
    t.mkdir()
    (t / "s1.jsonl").write_text(json.dumps({"text": setup["planted"]["token"]}))
    assert scan(setup, extra_paths=[t])["verdict"] == "leak"


def test_verbatim_excluded_file_is_a_leak(setup):
    (setup["tr"] / "work" / "copy.yaml").write_bytes((setup["repo"] / "experiments" / "p.yaml").read_bytes())
    r = scan(setup)
    assert r["verdict"] == "leak" and r["excluded_blob_hits"]


def test_forbidden_path_is_a_leak(setup):
    d = setup["tr"] / "work" / "research"
    d.mkdir()
    (d / "x.md").write_text("anything")
    r = scan(setup)
    assert r["verdict"] == "leak" and r["forbidden_paths"] == ["research/x.md"]


def test_excluded_fragment_needs_review_not_invalidation(setup):
    f = setup["tr"] / "work" / "src" / "pkg" / "__init__.py"
    f.write_text(f.read_text() + '\n"""\n' + SECRET_LINES + '\n"""\n')
    r = scan(setup)
    assert r["verdict"] == "needs_review" and r["passed"]
    assert r["fragment_hits"][0]["excluded_source"] == "research/notes.md"


def test_allowlisted_path_not_scanned(setup):
    env = setup["tr"] / "env"
    env.mkdir()
    (env / "x").write_text(setup["planted"]["token"])
    r = leakscan.scan(setup["tr"], setup["reg"], setup["idx"], allowlist={"paths": ["env/"]},
                      spec=setup["spec"])
    assert r["verdict"] == "pass"


def test_cli_exit_codes(setup, tmp_path):
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps(setup["reg"]))
    idx = tmp_path / "idx.json"
    idx.write_text(json.dumps(setup["idx"]))
    allow = tmp_path / "allow.yaml"
    allow.write_text("paths: []\n")
    args = ["scan", "--trial", str(setup["tr"]), "--registry", str(reg), "--index", str(idx),
            "--allowlist", str(allow)]
    # the CLI uses the real workspace spec for forbidden prefixes; the mini trial has none of them
    assert leakscan.main(args) == 0
    (setup["tr"] / "outbox" / "x").write_text(setup["planted"]["token"])
    assert leakscan.main(args) == 1
