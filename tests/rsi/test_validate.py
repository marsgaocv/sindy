"""RSI-I record schema and validator (research/rsi/rsi_trial_schema.yaml, tools/rsi/validate.py)."""
import json

import jsonschema
import pytest

from _rsi_common import ROOT
from rsi_records import clone, get, records, with_rerun
from tools.rsi import validate

SCHEMA = validate.load_schema()


def errs(recs):
    return validate.validate(recs, SCHEMA)


def test_schema_is_valid_draft_2020_12():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)


def test_no_placeholders_left_in_schema():
    text = (ROOT / "research" / "rsi" / "rsi_trial_schema.yaml").read_text()
    assert "<" + "WORKER_MODEL_ID>" not in text and "OD-RSI" not in text


def test_valid_set_passes():
    assert errs(records()) == []
    assert errs(with_rerun()) == []


def test_committed_price_table_validates():
    pt = json.loads((ROOT / "research/rsi/price_tables/PT-2026-11-03.json").read_text())
    assert errs([pt]) == []
    assert pt["live"] is False


def test_b_feedback_rejects_free_text_and_numbers():
    recs = clone(records())
    fb = get(recs, "FB-B1")
    fb["payload"]["checks"][0]["failures"][0]["message"] = "coef 0.1234 != 0.1235"
    assert any("message" in e for e in errs(recs))
    recs = clone(records())
    get(recs, "FB-B1")["payload"]["panel"] = {"runtime": 1.2}
    assert errs(recs)


def test_feedback_kind_must_match_arm():
    recs = clone(records())
    fb = get(recs, "FB-B1")
    fb["payload"] = get(recs, "FB-C1")["payload"]          # B receiving benchmark numbers
    assert errs(recs)
    recs = clone(records())
    get(recs, "FB-C1")["arm"] = "B"                         # mismatch with the trial's arm
    e = errs(recs)
    assert any(x.startswith("R3") for x in e)


def test_feedback_requires_sent_timestamp():
    recs = clone(records())
    del get(recs, "FB-C1")["sent"]
    assert errs(recs)


def test_cost_sum_and_money():
    recs = clone(records())
    get(recs, "COST-1")["processed_tokens"] = 1
    assert any(x.startswith("R5") for x in errs(recs))
    recs = clone(records())
    get(recs, "COST-1")["monetary_cost"] = 99.0
    assert any(x.startswith("R6") for x in errs(recs))
    recs = clone(records())
    del get(recs, "COST-1")["price_table_date"]
    assert errs(recs)                                       # money needs a dated price table


def test_unavailable_telemetry_is_allowed_but_explicit():
    recs = clone(records())
    c = get(recs, "COST-1")
    c.update(input_tokens="unavailable", processed_tokens="unavailable",
             telemetry_status="partial")
    c.pop("monetary_cost")
    assert errs(recs) == []
    del c["telemetry_status"]
    assert errs(recs)


def test_invalid_trial_needs_infra_incident():
    recs = clone(with_rerun())
    t = get(recs, "RT20270111-100000-B-0002")
    t["invalid_incident_id"] = "INC-0099"
    assert any(x.startswith("R7") for x in errs(recs))
    recs = clone(with_rerun())
    get(recs, "RT20270111-100000-B-0002")["invalid_cause"] = "agent_tool_crash"
    assert errs(recs)                                       # not an infrastructure cause


def test_incident_must_be_outside_sandbox_and_blind():
    recs = clone(with_rerun())
    get(recs, "INC-0001")["classified_before_outcome_scoring"] = False
    assert errs(recs)
    recs = clone(with_rerun())
    get(recs, "INC-0001")["after_final_submission"] = True
    assert any("output stands" in x for x in errs(recs))


def test_rerun_rules():
    recs = clone(with_rerun())
    get(recs, "B002")["status"] = "closed"                  # rerun of a valid block
    assert any(x.startswith("R8") for x in errs(recs))
    recs = clone(with_rerun())
    second = dict(get(recs, "B002r1"), id="B002r1")
    recs.append(dict(second))
    assert errs(recs)                                       # duplicate id / second rerun
    recs = clone(with_rerun())
    get(recs, "B002r1")["arms"] = ["B"]                     # an arm rerun alone
    assert any("every arm" in x for x in errs(recs))


def test_arm_a_single_submission():
    recs = clone(records())
    get(recs, "RT20270110-100000-B-0001")["arm"] = "A"
    get(recs, "FB-B1")["arm"] = "A"
    get(recs, "FB-B1")["payload"] = {"kind": "none"}
    recs.append(dict(get(recs, "SUB-B1"), id="SUB-B2", index=1))
    assert any(x.startswith("R9") for x in errs(recs))


def test_hybrid_requires_fields_and_disjoint_scopes():
    recs = clone(records())
    del get(recs, "RT20270110-100000-D-0001")["hybrid"]
    assert errs(recs)
    recs = clone(records())
    ws = get(recs, "RT20270110-100000-D-0001")["hybrid"]["workers"]
    ws[1]["file_scope"] = ["src/sindy/model.py"]
    assert any(x.startswith("R10") for x in errs(recs))


def test_transfer_learned_needs_source():
    recs = clone(records())
    del get(recs, "RT20270110-100000-D-0002")["transfer"]["source_trial_id"]
    assert errs(recs)


def test_study_protocol_fixed_analysis_constants():
    recs = clone(records())
    get(recs, "rsi-i-main-v1")["analysis"]["tau"]["runtime"] = 1.0
    assert errs(recs)
    recs = clone(records())
    get(recs, "rsi-i-main-v1")["rerun_policy"]["scope"] = "single_arm"
    assert errs(recs)


def test_attempt_outcome_memory_is_orchestrator_only():
    m = {"schema": "memory_entry/v1", "id": "M0001", "type": "attempt_outcome", "author": "agent",
         "attempt": 1, "text": "x"}
    assert errs([m])
    m["author"] = "orchestrator"
    assert errs([m]) == []


def test_cli(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records()))
    assert validate.main([str(p)]) == 0
    bad = records()
    bad[3]["arm"] = "Z"
    p.write_text("\n".join(json.dumps(r) for r in bad))
    assert validate.main([str(p)]) == 1
