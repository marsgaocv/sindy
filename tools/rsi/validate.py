"""Validate RSI-I records against research/rsi/rsi_trial_schema.yaml plus cross-record rules.

    python -m tools.rsi.validate records.jsonl [more.json ...]      # exit 1 on any error

Per record: JSON Schema (draft 2020-12) of the kind named by its `schema` field.
Across records (rules R1-R10, also listed in RSI_I_DESIGN.md section 8):
  R1  ids unique per kind
  R2  references resolve (session/submission -> trial, feedback/evaluation -> submission,
      checkpoint_score -> trial, trial -> block, infra_incident -> block and trials)
  R3  feedback.arm equals the arm of the submission's trial
  R4  arm B feedback carries no numeric value outside `remaining` (correctness only)
  R5  cost.processed_tokens equals the sum of the four token categories when all are known
  R6  cost.monetary_cost equals counts x the named price table (when the table is present)
  R7  an invalid trial names an infra_incident of the same block, classified before outcome
      scoring (or invalid_cause = leak with a leak_scan record of verdict leak)
  R8  a rerun block (attempt 1) points at an invalid block of the same task; one rerun at most;
      a rerun trial points at an invalid trial of the same arm
  R9  submissions per trial <= the study's max_submissions (arm A: exactly <= 1)
  R10 hybrid: concurrent propose_patch workers have pairwise disjoint file scopes
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jsonschema
import yaml

HERE = Path(__file__).resolve().parent
SCHEMA_DEFAULT = HERE.parents[1] / "research" / "rsi" / "rsi_trial_schema.yaml"
_DT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")


def load_schema(path: Path = SCHEMA_DEFAULT) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _format_checker():
    fc = jsonschema.FormatChecker()

    @fc.checks("date-time")
    def _dt(value):
        return not isinstance(value, str) or bool(_DT.match(value))
    return fc


_FC = _format_checker()


def kind_of(rec: dict) -> str:
    s = rec.get("schema", "")
    if not isinstance(s, str) or "/" not in s:
        raise ValueError("record has no `schema: <kind>/v1` field")
    return s.split("/")[0]


def record_errors(rec: dict, schema: dict) -> list[str]:
    try:
        kind = kind_of(rec)
    except ValueError as e:
        return [str(e)]
    if kind not in schema["$defs"]:
        return [f"unknown record kind {kind!r}"]
    sub = {"$schema": schema["$schema"], "$defs": schema["$defs"], "$ref": f"#/$defs/{kind}"}
    v = jsonschema.Draft202012Validator(sub, format_checker=_FC)
    return [f"{kind} {rec.get('id', '?')}: {'/'.join(map(str, e.absolute_path)) or '<root>'}: "
            f"{e.message[:300]}" for e in sorted(v.iter_errors(rec), key=lambda e: list(e.path))]


def _numbers_outside_remaining(obj, path=()):
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return ["/".join(path)]
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            if k == "remaining" and len(path) == 0:
                continue
            out += _numbers_outside_remaining(v, path + (k,))
        return out
    if isinstance(obj, list):
        out = []
        for i, v in enumerate(obj):
            out += _numbers_outside_remaining(v, path + (str(i),))
        return out
    return []


def monetary(cost: dict, table: dict) -> float | None:
    p = table["models"].get(cost.get("model_id", ""))
    keys = ("input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens")
    if p is None or any(not isinstance(cost.get(k), int) for k in keys):
        return None
    return (cost["input_tokens"] * p["input"] + cost["cache_creation_tokens"] * p["cache_write"]
            + cost["cache_read_tokens"] * p["cache_read"] + cost["output_tokens"] * p["output"]) / 1e6


def _costs(rec: dict):
    for k in ("cost", "totals"):
        if isinstance(rec.get(k), dict):
            yield rec[k]
    if rec.get("schema", "").startswith("cost/"):
        yield rec


def cross_errors(records: list[dict]) -> list[str]:
    errs = []
    by = defaultdict(dict)
    for r in records:
        try:
            k = kind_of(r)
        except ValueError:
            continue
        rid = r.get("id")
        if rid is None:
            continue
        if rid in by[k]:
            errs.append(f"R1 duplicate {k} id {rid}")
        by[k][rid] = r
    trials, blocks, subs = by["trial"], by["block"], by["submission"]
    sessions, incidents, tables = by["session"], by["infra_incident"], by["price_table"]
    studies = by["study_protocol"]

    def need(kind, rid, ctx):
        if rid is not None and rid not in by[kind]:
            errs.append(f"R2 {ctx}: unknown {kind} {rid}")

    for s in sessions.values():
        need("trial", s.get("trial_id"), f"session {s['id']}")
    for s in subs.values():
        need("trial", s.get("trial_id"), f"submission {s['id']}")
        need("session", s.get("session_id"), f"submission {s['id']}")
    for e in by["evaluation"].values():
        need("submission", e.get("submission_id"), f"evaluation {e['id']}")
    for c in by["checkpoint_score"].values():
        need("trial", c.get("trial_id"), f"checkpoint_score {c['id']}")
    if blocks:
        for t in trials.values():
            need("block", t.get("block_id"), f"trial {t['id']}")
    for inc in incidents.values():
        if blocks:
            need("block", inc.get("block_id"), f"infra_incident {inc['id']}")
        for tid in inc.get("trial_ids", []):
            need("trial", tid, f"infra_incident {inc['id']}")

    # R3, R4
    for f in by["feedback"].values():
        need("submission", f.get("submission_id"), f"feedback {f['id']}")
        sub = subs.get(f.get("submission_id"))
        tr = trials.get(sub.get("trial_id")) if sub else None
        if tr and tr.get("arm") != f.get("arm"):
            errs.append(f"R3 feedback {f['id']}: arm {f.get('arm')} but trial arm {tr.get('arm')}")
        if f.get("arm") == "B":
            nums = _numbers_outside_remaining(f.get("payload", {}))
            if nums:
                errs.append(f"R4 feedback {f['id']}: arm B payload carries numbers at {nums[:5]}")

    # R5, R6
    for r in records:
        for c in _costs(r):
            keys = ("input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens")
            vals = [c.get(k) for k in keys]
            if all(isinstance(v, int) for v in vals) and isinstance(c.get("processed_tokens"), int):
                if sum(vals) != c["processed_tokens"]:
                    errs.append(f"R5 {r.get('schema')} {r.get('id', '?')}: processed_tokens "
                                f"{c['processed_tokens']} != sum {sum(vals)}")
            if isinstance(c.get("monetary_cost"), (int, float)) and c.get("price_table_id") in tables:
                want = monetary(c, tables[c["price_table_id"]])
                if want is not None and not math.isclose(want, c["monetary_cost"], rel_tol=1e-6,
                                                         abs_tol=1e-9):
                    errs.append(f"R6 {r.get('schema')} {r.get('id', '?')}: monetary_cost "
                                f"{c['monetary_cost']} != {want:.6f} from {c['price_table_id']}")

    # R7
    leak_by_trial = {l.get("trial_id"): l for l in by["leak_scan"].values()}
    for t in trials.values():
        if t.get("status") != "invalid":
            continue
        if t.get("invalid_cause") == "leak":
            l = leak_by_trial.get(t["id"])
            if not l or l.get("verdict") != "leak":
                errs.append(f"R7 trial {t['id']}: invalid_cause leak without a leak_scan verdict leak")
            continue
        inc = incidents.get(t.get("invalid_incident_id"))
        if inc is None:
            errs.append(f"R7 trial {t['id']}: invalid without a known infra_incident")
            continue
        if inc.get("block_id") != t.get("block_id") or t["id"] not in inc.get("trial_ids", []):
            errs.append(f"R7 trial {t['id']}: incident {inc['id']} is for another block/trial")
        if inc.get("cause") != t.get("invalid_cause"):
            errs.append(f"R7 trial {t['id']}: invalid_cause differs from incident cause")
        if inc.get("after_final_submission"):
            errs.append(f"R7 trial {t['id']}: incident after the final submission does not "
                        f"invalidate the trial (its output stands)")

    # R8
    reruns = Counter()
    for b in blocks.values():
        if b.get("attempt") == 1:
            orig = blocks.get(b.get("rerun_of"))
            reruns[b.get("rerun_of")] += 1
            if orig is None:
                errs.append(f"R8 block {b['id']}: rerun_of unknown block {b.get('rerun_of')}")
            else:
                if orig.get("status") != "invalid" or not orig.get("invalid_incidents"):
                    errs.append(f"R8 block {b['id']}: rerun of a block that is not invalid by an "
                                f"infrastructure incident")
                if orig.get("task_id") != b.get("task_id"):
                    errs.append(f"R8 block {b['id']}: rerun uses a different task")
                if sorted(orig.get("arms", [])) != sorted(b.get("arms", [])):
                    errs.append(f"R8 block {b['id']}: rerun must include every arm of the block")
    for bid, n in reruns.items():
        if n > 1:
            errs.append(f"R8 block {bid}: {n} reruns (max 1)")
    for t in trials.values():
        if t.get("attempt") == 1:
            o = trials.get(t.get("rerun_of"))
            if o is None or o.get("status") != "invalid" or o.get("arm") != t.get("arm"):
                errs.append(f"R8 trial {t['id']}: rerun_of must be an invalid trial of the same arm")

    # R9
    max_sub = None
    for sp in studies.values():
        max_sub = sp.get("budget", {}).get("max_submissions")
    per_trial = Counter(s.get("trial_id") for s in subs.values())
    for tid, n in per_trial.items():
        t = trials.get(tid)
        if not t:
            continue
        cap = 1 if t.get("arm") == "A" else max_sub
        if cap is not None and n > cap:
            errs.append(f"R9 trial {tid}: {n} submissions > cap {cap} (arm {t.get('arm')})")

    # R10
    for t in trials.values():
        hy = t.get("hybrid") or {}
        ws = [w for w in hy.get("workers", []) if w.get("task") == "propose_patch"]
        for i in range(len(ws)):
            for j in range(i + 1, len(ws)):
                a, b = ws[i], ws[j]
                overlap = set(a.get("file_scope", [])) & set(b.get("file_scope", []))
                concurrent = not (a.get("ended") and b.get("started") and a["ended"] <= b["started"]
                                  or b.get("ended") and a.get("started") and b["ended"] <= a["started"])
                if overlap and concurrent:
                    errs.append(f"R10 trial {t['id']}: concurrent propose_patch workers share "
                                f"{sorted(overlap)}")
    return errs


def load_records(paths) -> list[dict]:
    out = []
    for p in paths:
        p = Path(p)
        text = p.read_text(encoding="utf-8")
        if p.suffix == ".jsonl":
            out += [json.loads(l) for l in text.splitlines() if l.strip()]
        else:
            d = json.loads(text)
            out += d if isinstance(d, list) else [d]
    return out


def validate(records: list[dict], schema: dict | None = None) -> list[str]:
    schema = schema or load_schema()
    errs = []
    for r in records:
        errs += record_errors(r, schema)
    return errs + cross_errors(records)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--schema", type=Path, default=SCHEMA_DEFAULT)
    a = ap.parse_args(argv)
    recs = load_records(a.files)
    errs = validate(recs, load_schema(a.schema))
    for e in errs:
        print(e)
    print(f"{len(recs)} records, {len(errs)} errors")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
