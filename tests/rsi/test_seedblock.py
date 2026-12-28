"""Named outcome seed block rsi-outcome-v1 (tools/rsi/seedblock.py; M7-R21)."""
import json

from tools.rsi import seedblock


def test_block_is_disjoint_and_below_final_tier():
    r = seedblock.check()
    assert r["ok"], r
    assert r["block"]["hi"] < 10000


def test_protocol_seed_extraction_sees_known_seeds():
    seeds = seedblock.protocol_seeds()
    assert 7001 in seeds and 11 in seeds
    assert not [s for s in seeds if 8100 <= s <= 8999]


def test_clash_is_detected(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "x.yaml").write_text("seeds: [8123]\nparams: {train_seed: 5}\n")
    r = seedblock.check(tmp_path)
    assert not r["ok"] and r["protocol_seed_clashes"] == [8123]
    assert 5 in seedblock.protocol_seeds(tmp_path)


def test_draw_stays_in_block(tmp_path):
    out = tmp_path / "seeds.json"
    h = seedblock.draw(20, out)
    d = json.loads(out.read_text())
    assert len(set(d["seeds"])) == 20
    assert all(8100 <= s <= 8999 for s in d["seeds"]) and len(h) == 64
