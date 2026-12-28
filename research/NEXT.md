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

Review (ab42bcd9): not verified, 2 major / 10 minor / 9 nits (reviews/M5.md). Fixed in 8e812e84, 15aac422,
d2d5f73d, d4e490a0, 53742c2b (response: reviews/M5-response.md; D-0024; F-0015, F-0016; errata
results/reports/m5_review_errata.md). Clean re-runs: m5b 799c, paired f322/d056, replay 20261227-200415.

Running: independent re-review of the fixes -> research/upstream/reviews/M5-rereview.md.

Next: address re-review findings (another re-review if code changes); D-record M5 verified; PROGRESS row;
tag checkpoint/m5-verified locally (NO push); final report; STOP (M6 not authorized).
M6 candidates recorded: compat WrappedOptimizer(native optimizer / plain linear model) (4 replay tests);
composite field libraries (PDE/weak inside GeneralizedLibrary); LIB-17 on fields; parameterized-library
column checks (review n-2); Q-08b v2 with per-column λ anchoring (optional).
On resume: `./h ci`, then continue the items above.
