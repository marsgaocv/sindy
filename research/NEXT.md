# Next

State: M0–M4 verified; M4 pushed to github.com/marsgaocv/sindy (main + tag checkpoint/m4-verified =
e1dcbe33, verified by fresh clone; research/push/M4_PUSH_AUDIT.md). **M5 active** on branch `work/m5`
(authorized 2026-12-27, D-0019; spec M5_DISPATCH.md; plan docs/plans/M5.md). M6 NOT authorized; no M5
push. Push via SSH needs `GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes"`
(global ~/.ssh/config is broken here; do not edit it).

Done in M5: upload + audit; F-0014 sandbox fix; carry-over nits + off-grid zoh reference test (301ada0e).

Running (worktree agents; if gone after a break, check `git branch | grep worktree` and
.claude/worktrees/ for committed work, then re-brief from docs/plans/M5.md):
- M5a batched certified STLSQ · M5b PDE capabilities · Q-08b ridge follow-up study

Next: merge each stream after review; then M5c variants (after M5a), the 3 pending DAT-09 upstream
tests via compat, full replay (671 tests by outcome), FEATURE_MATRIX, snapshots, suites, independent
review + re-review, tag checkpoint/m5-verified locally, report, STOP.
On resume: `./h ci`, then continue the items above.
