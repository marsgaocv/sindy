# Next

State: M0–M3 verified. **M4 in progress** (authorized 2026-12-27, D-0013..D-0015; plan docs/plans/M4.md),
branch `work/m4`. M5 NOT authorized. Backend NumPy/SciPy (D-0009); CONTRACTS-v0.4 (C5 amended, D-0016).

Done in M4 (evidence in the journal, E0114 onward):
- core paths: three trajectory modes, controls, DiscreteSINDy, irregular time, SavitzkyGolay, Tensor/Subset,
  threshold_units, sample weights, batched forecasts, io v2, compat + optional sklearn (tests/sindy/test_m4_*.py)
- S1 D-0011 verification + margin-aware gate + refinement (D-0016; results/reports/m4_d0011_verify.md, run 4)
- S4 replay reconciliation (research/upstream/REPLAY_RECONCILIATION_M4.md; replay results/replay/20261227-124016)
- S5 negative controls (results/reports/m4_negative_controls.md, all 11 detected)
- S6 differential (results/reports/m4_differential.md, 104 cases, all supports identical)
- S3 Torch measurement: prototypes/m4_torch/bench.py, results/reports/m4_torch_bench_run1.json (report pending)

Open in M4:
- S2 Q-08 study: delegated to an independent agent in a worktree (research/m4/Q08_PROTOCOL.md,
  experiments/m4-q08-v1.yaml, results/reports/m4_q08_study.md when merged). If the agent is gone after a
  session break, check `git branch -a | grep worktree` and .claude/worktrees/ for its committed work.
- S3 report + decision (no Torch path unless justified; batched NumPy kernel opportunity measured)
- FEATURE_MATRIX/PROGRESS updates, snapshot, `./h ci`, independent review + re-review, M4 report (stop after).
On resume: `./h ci`, then continue the open items above.
