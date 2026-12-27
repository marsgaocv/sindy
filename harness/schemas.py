"""Machine-readable record schemas (plan §10.1). Enforced by the harness and by ``./h ci``."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import jsonschema

EVENT_TYPES = [
    # global journal
    "session_start", "session_end", "decision", "attempt", "milestone",
    "run_start", "run_end", "run_rejected", "run_interrupted", "run_resume",
    "test_start", "test_end", "doctor", "case_quarantined", "verdict", "review",
    # per-run journal
    "case_start", "case_end", "case_reused", "case_abandoned",
]

EVENT = {
    "type": "object",
    "required": ["schema", "event_id", "type", "ts"],
    "properties": {
        "schema": {"const": "event/v1"},
        "event_id": {"type": "string", "pattern": "^[A-Z]+[0-9]{4,}$"},
        "type": {"enum": EVENT_TYPES},
        "ts": {"type": "string"},
        "run_id": {"type": "string"},
        "status": {"type": "string"},
    },
    "allOf": [
        {"if": {"properties": {"type": {"const": "run_end"}}},
         "then": {"required": ["run_id", "status", "counts"]}},
        {"if": {"properties": {"type": {"const": "case_end"}}},
         "then": {"required": ["task_key", "status", "result_sha256", "attempt"]}},
        {"if": {"properties": {"type": {"const": "case_start"}}},
         "then": {"required": ["task_key", "attempt"]}},
    ],
}

CASE_STATUSES = ["completed", "failed", "unsupported", "timeout", "interrupted", "rejected"]

PROTOCOL = {
    "type": "object",
    "required": ["protocol_id", "purpose", "suite", "systems", "tasks", "seeds", "dtype",
                 "splits", "selection", "hardware", "threads", "max_concurrent_jobs",
                 "allow_paid_jobs"],
    "additionalProperties": False,
    "properties": {
        "protocol_id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9._-]*-v[0-9]+$"},
        "purpose": {"enum": ["development", "harness-selftest", "reference-baseline",
                             "backend-pilot", "validation", "test", "differential"]},
        "stage": {"type": "string"},
        "suite": {"enum": ["quick", "standard", "full", "sealed"]},
        "frozen": {"type": "boolean"},
        "description": {"type": "string"},
        "allowed_adapters": {"type": "array", "items": {"type": "string"}},
        "systems": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        "tasks": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        "modes": {"type": "array", "items": {"enum": ["shared", "independent", "shared_support"]}},
        "seeds": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 0}},
        "replicates": {"type": "integer", "minimum": 1},
        "dtype": {"enum": ["float64", "float32"]},
        "splits": {"type": "string"},
        "selection": {"enum": ["default", "validation", "oracle"]},
        "hardware": {"enum": ["cpu", "gpu", "any"]},
        "threads": {"type": "integer", "minimum": 1},
        "max_concurrent_jobs": {"type": "integer", "minimum": 1},
        "allow_paid_jobs": {"const": False},
        "timeout_s": {"type": "number", "exclusiveMinimum": 0},
        "params": {"type": "object"},
        "case_params": {"type": "object",
                        "description": "per-system parameter overrides: {system: {k: v}}"},
        "grid": {"type": "object",
                 "description": "extra Cartesian axes: {name: [values]}"},
        "presets": {"type": "object", "additionalProperties": {"type": "object"},
                    "description": "named parameter bundles selected by a `preset` grid axis "
                                   "(deep-merged into the case params)"},
        "exclude": {"type": "array", "items": {"type": "object", "minProperties": 1},
                    "description": "cells removed from the product: each entry matches a case when "
                                   "all its keys (system/task/mode/seed or grid axis) are equal"},
        "expected": {"type": "object",
                     "description": "machine-checked verdicts, e.g. {must_fail: {metric: ..., "
                                    "op: '<', value: ...}} (checked by ./h verdict)"},
        "metrics": {"type": "array", "items": {"type": "string"}},
        "failure_handling": {"type": "string"},
        "statistical_unit": {"type": "string"},
        "scoring_version": {"type": "string"},
        "sandbox": {"type": "boolean"},
    },
}

CASE_INPUT = {
    "type": "object",
    "required": ["run_id", "task_key", "case", "protocol_id", "output_dir"],
}

CASE_RESULT = {
    "type": "object",
    "required": ["schema", "task_key", "status", "metrics"],
    "properties": {
        "schema": {"const": "case_result/v1"},
        "task_key": {"type": "string"},
        "status": {"enum": CASE_STATUSES},
        "metrics": {"type": "object"},
        "timings": {"type": "object"},
        "failure_reason": {"type": ["string", "null"]},
        "provenance": {"type": "object"},
        "artifacts": {"type": "object"},
    },
}


def validate_event(ev: dict[str, Any]) -> None:
    jsonschema.validate(ev, EVENT)


def validate_protocol(p: dict[str, Any]) -> None:
    jsonschema.validate(p, PROTOCOL)


def validate_case_result(r: dict[str, Any]) -> None:
    jsonschema.validate(r, CASE_RESULT)


def canonical_hash(obj: Any) -> str:
    """sha256 of canonical JSON (sorted keys, no whitespace)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
