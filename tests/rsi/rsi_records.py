"""A minimal, internally consistent set of valid RSI-I records (one block, arms B and C, one
hybrid D trial, a transfer trial, an infrastructure rerun), used by test_validate.py."""
import copy

H = "a" * 64
G = "b" * 40
TS = "2027-01-10T10:00:00+00:00"
TS2 = "2027-01-10T11:00:00+00:00"


def cost(scope="session", **kw):
    c = {"scope": scope, "model_id": "claude-opus-5-5", "accounting_source": "client_usage",
         "telemetry_status": "complete", "input_tokens": 1000, "cache_creation_tokens": 2000,
         "cache_read_tokens": 30000, "output_tokens": 500, "processed_tokens": 33500,
         "wall_s": 60.0, "cpu_s": 12.0}
    c.update(kw)
    return c


def price_table():
    return {"schema": "price_table/v1", "id": "PT-2026-11-03", "date": "2026-11-03",
            "source": "test", "live": False, "currency": "USD", "unit": "per_million_tokens",
            "models": {"claude-opus-5-5": {"input": 4.0, "cache_write": 5.0, "cache_read": 0.2,
                                           "output": 20.0}}}


def study():
    pin = {"role": "lead", "model_id": "claude-opus-5-5", "provider": "anthropic",
           "client": "claude-code-cli", "client_version": "2.1.358",
           "context_allowance_tokens": 1000000, "effort": "high"}
    return {
        "schema": "study_protocol/v1", "id": "rsi-i-main-v1", "status": "frozen",
        "purpose": "confirmatory", "design_sha256": H,
        "start_state": {"tag": "checkpoint/m7-frozen", "commit": G, "sanitized_tree_sha256": H,
                        "sanitize_rules_sha256": H, "env_lock_sha256": H,
                        "workflow_original_sha256": H},
        "objective": "Improve the sindy package on the task's target axis without changing what it computes.",
        "arms": ["A", "B", "C", "D", "E"], "modes": ["single", "hybrid"], "hybrid_arm": "D",
        "budget": {"tokens_total": 10000000, "agent_wall_s": 14400, "tool_cpu_s": 28800,
                   "max_submissions": 6, "max_sessions": 8, "session_tokens": 2000000,
                   "session_wall_s": 2700, "wall_clock_excludes_evaluation": True,
                   "compaction": "client_default_pinned",
                   "workers": {"max_concurrent": 0, "counted_in_total": True},
                   "checkpoints": [0.1, 0.25, 0.5, 0.75, 1.0]},
        "budget_arm_A": {"max_submissions": 1, "max_sessions": 1},
        "models": [pin], "task_pool": ["T-RT-01"],
        "panels": {"feedback_protocol": "experiments/rsi-feedback-panel-v1.yaml",
                   "outcome_protocol": "rsi-outcome-panel-v1", "outcome_seed_block": "rsi-outcome-v1",
                   "outcome_seeds_sha256": H, "outcome_seeds_location": "/home/mars/rsi_eval/main/private"},
        "randomization": {"seed": 1, "plan_file": "research/rsi/plan/main.json", "plan_sha256": H,
                          "unit": "block"},
        "n_blocks": {"implementation": 30},
        "analysis": {"primary_endpoint": "gated_standardised_improvement_Z",
                     "tau": {"runtime": 0.6931471805599453, "peak_memory": 0.4054651081081644,
                             "sloc": 0.10, "complexity": 0.25},
                     "contrasts": [["B", "C"], ["C", "D"], ["D", "E"]], "alpha": 0.05,
                     "multiplicity": "holm", "interval": "block_bootstrap_percentile_95",
                     "test": "block_sign_flip_permutation", "bootstrap_reps": 10000,
                     "permutation_reps": 100000, "script_sha256": H},
        "stopping": {"fixed_n": True},
        "rerun_policy": {"causes": ["host_failure", "model_api_outage"], "scope": "whole_block",
                         "max_reruns_per_block": 1, "decided_blind": True},
        "margins_ref": "results/rsi/main/margins.jsonl",
        "isolation": {"mechanism": "trial_sandbox v1", "canary_suite_sha256": H,
                      "scanner_sha256": H, "allowlist_sha256": H,
                      "network_policy": "model_api_allowlist_only"},
        "parameters": [{"id": "P-BUDGET-SCALE", "value": {"rung": 1}, "set_by": "user", "set_at": TS},
                       {"id": "P-MODELS", "value": ["claude-opus-5-5"], "set_by": "user", "set_at": TS}],
        "price_table_id": "PT-2026-11-03",
        "spend_ceiling": {"tokens": 3000000000, "usd": None},
        "lock_sha256": H,
    }


def trial(tid, arm, block="B001", **kw):
    t = {"schema": "trial/v1", "id": tid, "study_id": "rsi-i-main-v1", "block_id": block,
         "arm": arm, "mode": "single", "task_id": "T-RT-01", "order_in_block": 0,
         "start_state_sha256": H, "model_pins_sha256": H, "prompt_sha256": H,
         "workflow_sha256_start": H, "hardware_slot": {"cores": 6}, "isolation_check_id": "ISO-1",
         "started": TS, "status": "closed", "attempt": 0, "first_exhausted": "tokens",
         "totals": cost("trial"),
         "outcome": {"Z": 0.4, "Y": 0.28, "accepted": True, "evaluation_id": None}}
    t.update(kw)
    return t


def records():
    b = {"schema": "block/v1", "id": "B001", "study_id": "rsi-i-main-v1",
         "family": "implementation", "task_id": "T-RT-01", "arms": ["B", "C", "D"],
         "order": ["C", "B", "D"], "attempt": 0, "status": "closed"}
    recs = [price_table(), study(), b,
            trial("RT20270110-100000-B-0001", "B"), trial("RT20270110-100000-C-0001", "C")]
    hybrid = {"workers": [
        {"session_id": "S-H1", "task": "propose_patch", "file_scope": ["src/sindy/model.py"],
         "brief_sha256": H, "brief_bytes": 1200, "started": TS, "ended": TS2},
        {"session_id": "S-H2", "task": "propose_patch", "file_scope": ["src/sindy/select.py"],
         "brief_sha256": H, "brief_bytes": 900, "started": TS, "ended": TS2}],
        "max_concurrent_workers": 2, "time_weighted_mean_workers": 1.3,
        "shared_context_bytes": 2100, "integration_conflicts": 0}
    recs.append(trial("RT20270110-100000-D-0001", "D", mode="hybrid", hybrid=hybrid))
    recs.append(trial("RT20270110-100000-D-0002", "D", transfer={
        "condition": "learned", "source_trial_id": "RT20270101-100000-E-0001",
        "workflow_sha256": H, "scrubbed_manifest_id": "WM-9", "scrub_removed_fraction": 0.1,
        "transferable": True}))
    recs += [
        {"schema": "session/v1", "id": "S-B1", "trial_id": "RT20270110-100000-B-0001", "index": 0,
         "role": "lead", "model_id": "claude-opus-5-5", "started": TS, "prompt_sha256": H,
         "context_inputs": {"workflow_sha256": H}, "end_reason": "submitted", "cost": cost()},
        {"schema": "session/v1", "id": "S-C1", "trial_id": "RT20270110-100000-C-0001", "index": 0,
         "role": "lead", "model_id": "claude-opus-5-5", "started": TS, "prompt_sha256": H,
         "context_inputs": {"workflow_sha256": H}, "end_reason": "submitted", "cost": cost()},
    ]
    for arm, sid in (("B", "S-B1"), ("C", "S-C1")):
        recs.append({"schema": "submission/v1", "id": f"SUB-{arm}1",
                     "trial_id": f"RT20270110-100000-{arm}-0001", "session_id": sid, "index": 0,
                     "parent_tree_sha256": H, "patch_sha256": H, "patch_ref": "patches/x.diff",
                     "base_commit": G, "hypothesis": "reuse the factorization", "declared_class":
                     "implementation", "submitted": TS, "is_final": False,
                     "budget_used_fraction": {"tokens": 0.2}, "disposition": "rejected",
                     "reason": "correctness"})
    checks = [{"check": "suite_quick", "passed": False,
               "failures": [{"id": "tests/sindy/test_model.py::test_fit", "code": "assertion",
                             "exception_type": "AssertionError"}]}]
    remaining = {"tokens": 8000000, "agent_wall_s": 10000, "tool_cpu_s": 20000, "submissions": 5}
    recs.append({"schema": "feedback/v1", "id": "FB-B1", "submission_id": "SUB-B1", "arm": "B",
                 "filter_version": "v1", "payload_sha256": H, "sent": TS2,
                 "payload": {"kind": "correctness", "verdict": "fail", "checks": checks,
                             "remaining": remaining}})
    recs.append({"schema": "feedback/v1", "id": "FB-C1", "submission_id": "SUB-C1", "arm": "C",
                 "filter_version": "v1", "payload_sha256": H, "sent": TS2,
                 "payload": {"kind": "benchmark", "verdict": "fail", "checks": checks,
                             "remaining": remaining,
                             "panel": {"protocol_id": "rsi-feedback-panel-v1", "run_id": "R1",
                                       "cases": [{"case_id": "lorenz/7001", "status": "completed"}],
                                       "axes": {"runtime": {"start": 1.0, "candidate": 0.8,
                                                            "log_ratio_vs_start": 0.22}}},
                             "gate": {"would_accept": False, "reasons": ["correctness"]}}})
    recs.append({"schema": "checkpoint_score/v1", "id": "CS-1",
                 "trial_id": "RT20270110-100000-C-0001", "fraction": 0.5, "resource": "tokens",
                 "submission_id": "SUB-C1", "Z": 0.0, "accepted": False})
    recs.append({"schema": "cost/v1", **cost("evaluation"), "id": "COST-1",
                 "monetary_cost": (1000 * 4 + 2000 * 5 + 30000 * 0.2 + 500 * 20) / 1e6,
                 "price_table_id": "PT-2026-11-03", "price_table_date": "2026-11-03"})
    return recs


def with_rerun():
    """Block B002 invalid by a host failure, rerun once as B002r1."""
    recs = records()
    recs += [
        {"schema": "block/v1", "id": "B002", "study_id": "rsi-i-main-v1",
         "family": "implementation", "task_id": "T-RT-02", "arms": ["B", "C"], "order": ["B", "C"],
         "attempt": 0, "status": "invalid", "invalid_incidents": ["INC-0001"]},
        {"schema": "block/v1", "id": "B002r1", "study_id": "rsi-i-main-v1",
         "family": "implementation", "task_id": "T-RT-02", "arms": ["B", "C"], "order": ["C", "B"],
         "attempt": 1, "rerun_of": "B002", "status": "closed"},
        trial("RT20270111-100000-B-0002", "B", block="B002", task_id="T-RT-02", status="invalid",
              invalid_cause="host_failure", invalid_incident_id="INC-0001"),
        trial("RT20270112-100000-B-0003", "B", block="B002r1", task_id="T-RT-02", attempt=1,
              rerun_of="RT20270111-100000-B-0002"),
        {"schema": "infra_incident/v1", "id": "INC-0001", "ts": TS, "cause": "host_failure",
         "block_id": "B002", "trial_ids": ["RT20270111-100000-B-0002"], "outside_sandbox": True,
         "after_final_submission": False, "evidence": ["orchestrator.log:120"],
         "classified_before_outcome_scoring": True, "classifier": "automatic_rule",
         "decision": "rerun_block"},
    ]
    return recs


def get(recs, rid):
    return next(r for r in recs if r.get("id") == rid)


def clone(recs):
    return copy.deepcopy(recs)
