# Next

State: M0–M4 verified; M4 pushed to github.com/marsgaocv/sindy (main + tag checkpoint/m4-verified =
e1dcbe33, verified by fresh clone; research/push/M4_PUSH_AUDIT.md). **M5 active** on branch `work/m5`
(authorized 2026-12-27, D-0019; spec M5_DISPATCH.md; plan docs/plans/M5.md). M6 NOT authorized; no M5
push. Push via SSH needs `GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes"`
(global ~/.ssh/config is broken here; do not edit it).

Done in M5: upload + audit; F-0014; carry-over (301ada0e); D-0020..D-0023; Q-08b, M5a (not promoted), M5b PDE,
compat PDE, M5c variants, negative controls, compat M5c all merged; replay 20261227-190323 (671: 323 pass, 14
classified failures, 295 excl, 0 pending); paired regressions; FEATURE_MATRIX M5 note; standard + full suites
695 passed/1 skipped; snapshot results/trajectory/m5.jsonl (f2023e9e).

M5 verified and pushed (main + tag checkpoint/m5-verified = 477beadc; research/push/M5_PUSH_AUDIT.md).
**M6 active** on branch `work/m6` (D-0026; plan docs/plans/M6.md). Stop before M7; do NOT push M6.

Next: launch streams A (forecasting), B (selection), D (engineering) in worktrees; then lead integration,
tutorials, M6c protocol (preregister before runs), runs, review + re-review, tag, report, STOP.
On resume: `./h ci`; `git branch | grep worktree`; re-brief from docs/plans/M6.md.
