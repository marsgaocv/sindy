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

**M5 verified** (D-0025), tag `checkpoint/m5-verified` (local only; NOT pushed). Reviews: reviews/M5.md,
M5-rereview.md, M5-rereview-2.md; response M5-response.md. Final report delivered; waiting for the user.
Do NOT start M6 and do NOT push M5 without explicit authorization.

M6 candidates recorded: compat WrappedOptimizer(native optimizer / plain linear model) (5 replay failures);
composite field libraries (PDE/weak inside GeneralizedLibrary); LIB-17 on fields; parameterized-library
column checks (review n-2); weak quadrature for p > 24 (R2-1); byte-bounded weight cache (R2-2);
unit-independent constraint-violation test (R2-3); optional Q-08b v2 with per-column λ anchoring.
On resume: `./h ci`.
