# Next

State: M0–M6 verified. M6 pushed: github main = tag checkpoint/m6-verified = 2642ffe1
(research/push/M6_PUSH_AUDIT.md, fresh clone verified). **M6.5 + M7 active** on branch `work/m7`
(D-0029; plan docs/plans/M6.5.md). Stop before M8, before pushing M7, and before touching sealed
data (no `purpose: test`, never read /home/mars/sindy_private). Push needs the per-command
`GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes"`.

Done: M6.5 (D-0030); M7 freeze v1 → independent review NOT VERIFIED (research/upstream/reviews/M7.md)
→ fixes merged (D-0031): bench protocol v2 frozen (92429efb, manifest v2 248594d1), v2 baselines
(ef8f3867, results/reports/m7_baseline_v2.md), RSI-I design v1 frozen, audits regenerated, perf
repeated baseline, F-0021/F-0022. docs/plans/M8.md is a PROPOSAL (not authorized).

M7 VERIFIED (D-0032; reviews/M7-rereview.md, M7-response.md); tag `checkpoint/m7-frozen` (local, not pushed).
STOPPED before M8 (user instruction). Awaiting the user: O-1 (M6.5 defaults → M7.1 re-freeze of
selected + history settings), RSI-I spend authorization and model versions, M8 authorization, M7 push.
M8 binding conditions: docs/plans/M8.md (RSI-I v1.1, perf H-8, OPT-16 erratum, INT-03 CI).
On resume: `./h ci`; read research/upstream/reviews/M7-response.md and docs/plans/M8.md.
