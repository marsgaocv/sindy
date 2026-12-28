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

Next: independent re-review of the fixes (same reviewer) → fix any findings → tag
`checkpoint/m7-frozen` locally (no push) → end-of-M7 report with user decisions (O-1 / M7.1 re-freeze,
RSI-I spend + model versions, M8 authorization). Then STOP.
On resume: `./h ci`; `git branch | grep worktree`; read research/upstream/reviews/M7*.md.
