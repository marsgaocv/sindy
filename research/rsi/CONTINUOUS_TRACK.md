# RSI-I continuous autonomous-improvement track — v1, FREEZE-READY CANDIDATE

> Status: freeze-ready candidate (2026-12-28), frozen by the lead together with
> `RSI_I_DESIGN.md` v1. This is MASTER_PLAN §9.1 "construction and continuous development"
> after M7. It is **not** a controlled trial. Its records, branches, evaluator slots and reports
> are separate, and its results are **never pooled** with the controlled study (A–E, hybrid,
> transfer) in any table, figure, estimate or test.

## 1. Purpose and what it may claim

Open-ended engineering improvement of the package from the M7 frozen tag, in bounded blocks,
with full project context. It produces (i) a better package on a constant-coverage basis and
(ii) a cost-annotated history of attempts (§9.4 plots: complexity, runtime, memory, discovery,
forecast quality and coverage against attempts, tokens, compute and $). It may claim
*software improvement with its cost*. It may not claim recursive self-improvement, an arm effect
or a causal effect of feedback, memory or workflow: those come only from the controlled study
and the transfer test.

## 2. Separation from the controlled study

| Aspect | Continuous track | Controlled study |
|---|---|---|
| Branch / tree | `rsi/continuous` from the M7 tag in its own worktree; trade-offs on `rsi/pareto` | throw-away single-commit repositories under `/home/mars/rsi_trials/` |
| Information | full project context (journals, results, decisions) except the items in §3 | sanitised tree only |
| Evaluator | the same frozen evaluator, margins and gate, on the **feedback (development) panel** only | feedback panel for feedback, sealed outcome panel for outcomes |
| Records | global journal (`./h log attempt --patch --hypothesis --disposition`) + `cost/v1` with `scope: continuous_attempt` in `results/rsi/continuous/` | `rsi_eval/<study>/` then `results/rsi/<study>/` |
| Compute slots | lead/continuous cores; never the quiet timing cores while a block's outcome scoring runs | agent, feedback and timing slots of §9.2 |
| Spend | its own authorization line (separate ceiling) | the study's ceiling |

Merges: no trial patch enters `rsi/continuous` before the controlled study is closed and
analysed; afterwards a trial patch may be proposed only as an ordinary continuous-track attempt
with attribution. The controlled study always starts from the M7 tag, never from a
continuous-track commit. `rsi/continuous` is never merged into any arm and is not pushed without
user authorization.

## 3. Isolation (M7-R21: no longer unsandboxed)

The track's agent sessions run under the RSI trial sandbox spec (`trial_sandbox.py`, H-2) with
a different mask list: the repository and its worktree are visible (that is its context), but
`/home/mars/rsi_eval` (outcome seeds, truth, evaluation records, transcripts), every
`/home/mars/rsi_trials` root, `/home/mars/sindy_private` and the final-test tier are masked;
network is API-only through the same proxy; candidate code is evaluated inside the evaluation
sandbox (H-5). Outcome-panel seeds are never available to it. The canary scan
(`tools/rsi/leakscan.py`, registry of the running study) runs over the track's worktree and
transcripts after every block; a canary hit halts the track and the controlled study until the
breach is explained.

## 4. Loop per attempt (MASTER_PLAN §9.3)

1. One measurable bottleneck with evidence, intended benefit, risk, affected cases and a
   falsifiable hypothesis `H-nnnn` in `research/HYPOTHESES.md`.
2. Reproduce the parent result; patch in an isolated worktree; unrelated changes separate.
3. Quick + targeted adversarial tests; paired Standard before promoting material changes.
4. Reject correctness failures, leakage, coverage loss, altered objectives, disallowed
   dependencies, evaluation tampering; retain failed artifacts; quarantine uncertain numerical
   differences for independent review.
5. Promote only through the §1.5 gate of the design (same margins, same evaluator, feedback
   panel); trade-offs go to `rsi/pareto`; no single weighted reward.
6. Journal entry with parent and candidate identities and cost record; snapshot
   (`sindy-bench/tools/snapshot.py`) for accepted changes; revert rejected edits only in
   agent-owned worktrees.
7. Block review (below).

Change classes: implementation and numerical (§6.4 classes 1–2) only; class 3 (algorithm)
changes go to a separate human-defined study branch, and agent-led algorithm invention is RSI-II.

## 5. Blocks, budget and stopping

- **Block** = 10 attempts. **Block 1 is the ten-attempt pilot** (MASTER_PLAN §9.1).
- **Per-attempt caps:** 3 M processed tokens, 90 min agent wall, 4 CPU-h tool compute.
- **Default request:** 4 blocks (40 attempts): ≈ 17 M / 62 M / 120 M tokens (low / central /
  high), ≈ $20 / $76 / $178 at `PT-2026-11-03` (not live). The amount is part of the user's
  spend authorization (parameter a); the rules below are fixed.
- **Block review** (journalled): marginal gain (accepted changes, Pareto movement), unresolved
  regressions, duplicated attempts (same files and hypothesis class), remaining budget, open
  hypotheses.
- **Plateau:** a block with 0 accepted changes and median attempt improvement below the target
  margin. After one plateau, redirect to a different bottleneck class (another axis or module).
- **Stop** at the first of: two consecutive plateau blocks; no open testable hypothesis in
  `research/HYPOTHESES.md`; the authorized ceiling. **Extension** beyond the authorized blocks
  only with a new authorization, and only if the last block was not a plateau and open
  hypotheses remain.

## 6. Reporting

Three separate tables, never merged: construction (M0–M7, tokens "unavailable"); continuous
constant-coverage improvement (this track, with tokens and $ from M8 on); controlled trials.
Development-panel gains of this track are reported as development gains; independent final
evaluation happens in M9 on the frozen release candidate, not here. Every attempt (accepted,
rejected, quarantined, trade-off) appears with its cost; failed attempts are never dropped.
