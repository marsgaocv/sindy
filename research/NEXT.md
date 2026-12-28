# Next

State: M0–M4 verified; M4 pushed to github.com/marsgaocv/sindy (main + tag checkpoint/m4-verified =
e1dcbe33, verified by fresh clone; research/push/M4_PUSH_AUDIT.md). **M5 active** on branch `work/m5`
(authorized 2026-12-27, D-0019; spec M5_DISPATCH.md; plan docs/plans/M5.md). M6 NOT authorized; no M5
push. Push via SSH needs `GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes"`
(global ~/.ssh/config is broken here; do not edit it).

Done in M5: upload + audit; F-0014 sandbox fix; carry-over nits + off-grid zoh reference test (301ada0e);
D-0020 implicit models adapter-only; Q-08b merged (D-0021, no change); M5a merged + not promoted, removed from
src (D-0022, patch in research/attempts/); M5b PDE merged (fdbe12a4).

Running: lead replication run of m5b-pde-v1 on merged code (compare vs R20261227-171555-…-1ea2 with
`./h diff`); worktree agents M5c variants and compat PDE wrappers + M5 replay reconciliation. If gone after
a break: `git branch | grep worktree`, check .claude/worktrees/, re-brief from docs/plans/M5.md.

Next: merge M5c and compat; compat wrappers for M5c features + flip their replay classification; FEATURE_MATRIX
update; Standard + M5 suites, paired M3/M4 regressions (S6 m4-differential, M3 differential), negative
controls, snapshot; independent review + re-review; tag checkpoint/m5-verified locally; report; STOP.
On resume: `./h ci`, then continue the items above.
