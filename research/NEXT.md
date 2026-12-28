# Next

State: M0–M6 verified. M6 pushed: github main = tag checkpoint/m6-verified = 2642ffe1
(research/push/M6_PUSH_AUDIT.md, fresh clone verified). **M6.5 + M7 active** on branch `work/m7`
(D-0029; plan docs/plans/M6.5.md). Stop before M8, before pushing M7, and before touching sealed
data (no `purpose: test`, never read /home/mars/sindy_private). Push needs the per-command
`GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes"`.

In flight (worktree agents): M6.5a selection adapter/analysis; M6.5b stability adapter/analysis
(+ tune_context horizons passthrough); M6.5c constraint check, evaluator clean-state fix,
m6c-pilot-v1r replication protocol, WrappedOptimizer bug entry; RSI-I design draft (research/rsi/).

Then: merge → write preregistrations research/m6_5/M65A_PROTOCOL.md, M65B_PROTOCOL.md → freeze
m65a-selection-v1, m65b-stability-v1, m6c-pilot-v1r → run → analyse → findings + recommended
defaults (user decision) → M7 freeze package (docs/plans/M7.md) → review + re-review → tag → report.
On resume: `./h ci`; `git branch | grep worktree`; re-brief from docs/plans/M6.5.md.
