# Upstream bug registry (PySINDy)

Registry of correctness and robustness defects in PySINDy, one minimal reproducer each.
BUGS.md and registry.jsonl are **generated** by `build_registry.py` from `meta/BUG-*.json`
(hand-written fields) and `results.jsonl` (written by `run_all.sh`). `status` and
`affected_versions` are never typed by hand, so the two files always agree with the runs.

## Method

- **Sources.** CONFIRMED findings in `docs/reference/FINDINGS.md` (REF-*) and
  `docs/reference/audit/{core_api,libraries_differentiation,optimizers,tests_examples_history}.md`
  (CA-*, LD-*, OP-*, TH), plus the `issues` column of `research/upstream/capability_rows.jsonl`.
  Every reproducer is new and minimal; earlier probe scripts were used only for ideas.
- **Independent check.** PySINDy is not ground truth. Each script computes the expected answer
  another way: an analytic solution, a hand-written NumPy/SciPy computation, exact rational
  arithmetic, or the stated contract (sklearn estimator rules, the docstring, the pickle
  protocol). The pass criterion comes from the finding's own claim.
- **Result line.** Each script prints its environment (python, pysindy version and path,
  numpy, scipy, sklearn), details, and one final line `RESULT: REPRODUCED | NOT_REPRODUCED |
  NOT_APPLICABLE` (API absent in that version). It exits 0 in all three cases. A nonzero
  exit means the script itself crashed; `run_all.sh` records that as `untested`.
- **Status.** `confirmed` = REPRODUCED on v2.1.0 or main. `not-reproduced` = did not
  reproduce on any tested version (kept, not deleted). `hypothesis` = the reproducer confirms
  what the code computes, but the claim is about intent (BUG-0038).
- **Fields.** `classification` uses the plan §6.4 vocabulary (reference bug / convention
  mismatch / numerical ambiguity / documentation defect / unresolved). `severity` is one of
  silent-wrong-result / crash / misleading-warning-or-doc / robustness. `regression_test` is
  `pending` (the package team fills it in). `verified_by` lists `registry-agent`; a separate
  verifier adds a second entry.
- **Upstream issues.** `research/upstream/github_issues.jsonl` holds titles only, with no
  bodies. Links marked "possibly related (title match only)" are title matches the registry
  agent did not read. They are leads, not attributions.

## Versions tested

| label | how | notes |
|---|---|---|
| v2.1.0 | `/home/mars/anaconda3/envs/sindy-ref/bin/python` (site-packages pysindy 2.1.0, cvxpy 1.7.5, numpy 2.4.6, scipy 1.17.1, sklearn 1.9.1) | pinned reference |
| main@c4421fc | same interpreter, `PYTHONPATH=/home/mars/sindy_upstream/pysindy PYTHONDONTWRITEBYTECODE=1` | read-only clone; `__version__` still reports 2.1.0, so each log prints `pysindy.__file__` (inside the clone) |
| v2.0.0 | wheel from `pip download pysindy==2.0.0 --no-deps`, unpacked to `/tmp/claude-1038/pysindy200/src`, on `PYTHONPATH` | **partially testable only.** v2.0.0 calls sklearn's private `_preprocess_data` with the pre-1.6 return arity, so every optimizer fit fails in this environment (upstream #667 reports the same error). `_common.call` detects that error and exits 3, recorded as `untested`. Results for v2.0.0 cover only code paths that do not fit an optimizer, plus scripts whose API check returns NOT_APPLICABLE. |

Rerun: `./run_all.sh` (all) or `./run_all.sh BUG-0001 BUG-0002` (subset, merged into
results.jsonl), then `python build_registry.py`. Logs: `logs/<id>__<version>.log`.
