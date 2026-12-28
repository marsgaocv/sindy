# Next

State: M0–M6 verified. M5 is pushed to github.com/marsgaocv/sindy (main + tag
checkpoint/m5-verified = 477beadc; research/push/M5_PUSH_AUDIT.md). **M6 verified** on branch
`work/m6` (D-0028), tag `checkpoint/m6-verified` — local only. **Do NOT push M6** and **do NOT
start M7** until the user authorizes them. Push via SSH needs
`GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes"`
(the global ~/.ssh/config is broken here; do not edit it).

Waiting on the user:
- M6 acceptance, push of `checkpoint/m6-verified`, and M7 authorization.
- Preregistered follow-up on the discovery rule under noise (m6c_findings.md §3) and on rollout
  horizons for chaotic systems.
- M7 freeze items (end-of-M6 report §8): drop x_query/x0 under observed_test; equivalence margin
  over completed cases (Addendum C); upstream bug entry for WrappedOptimizer.predict; n-4, n-5,
  n-11..n-13; context n_bootstrap; direct vs recursive equal-budget comparison; wall-time budget.

On resume: `./h ci`; `git branch | grep worktree`; read research/upstream/reviews/M6-rereview.md.
