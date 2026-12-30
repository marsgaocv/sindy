# M8a–M8d push audit (2026-12-30)

Authorized by the user (M8d instruction: "Once verified, audit everything being published, then
push the completed M8a–M8d work to GitHub main. Preserve the frozen M7 checkpoint and Git
history."). Pushed `rsi/continuous` HEAD 47d0323262 as `main`: a fast-forward
a089e5cd..47d0323262 of 44 commits. No force push and no history rewrite. Tags were not pushed:
`checkpoint/m8d-verified` (47d0323262) exists locally only. The remote `checkpoint/m7-frozen`
(a089e5cd) is unchanged. SSH used a temporary per-command `GIT_SSH_COMMAND`; ~/.ssh/config was
not changed.

## Outgoing content
- 44 commits, all authored and committed as the configured git user (email public by the user's
  option B, D-0019), each with the Claude co-author line.
- 108k+ changed paths, mostly benchmark run records (results/runs), M8a evaluation records and
  M8b/M8d identity runs. Pack 73.8 MB. Largest blob 2.1 MB (a run's events.jsonl). Run `.npz`
  artifacts of the identity runs are git-ignored.
- **Secrets scan** (private keys, GitHub/Anthropic/AWS/Slack token patterns) over every changed
  text file: 0 hits.
- **Emails in file contents:** only `git@github.com`.
- **Home paths:** `/home/mars`, and the conda build path `/home/task_…` in env freezes (both
  accepted at M7).
- **`sindy_private`:** path mentions in rule text only (DECISIONS, NEXT, FAILURES, protocol and
  agent briefs). No contents.
- **Sealed data:** no run config with `purpose: test`; no final or hidden seeds; no file from the
  private directory.
- **Excluded:** `.claude/` worktrees, and the uncommitted identity-registry patch (kept as
  results/m8b/identity/final/adapters_registry_v2.patch). harness/adapters.yaml and the frozen
  adapters are unchanged.

## Verification after the push
- **Fresh clone** of git@github.com:marsgaocv/sindy.git: HEAD = 47d0323262. Tags m4 e1dcbe33,
  m5 477beadc, m6 2642ffe1 and m7-frozen a089e5cd are unchanged. `git fsck` is clean.
- **Clean install** (new venv, `pip install .`, NumPy 2.4.6 and SciPy 1.17.1 from PyPI): imports
  0.3.0.dev0 and fits.
- **`./h ci` in the fresh clone:** validate 111 journals, 0 problems; quick suite PASS.
- **`freeze_manifest_v2 --check`:** differences only in `src/sindy/*`, the package group, which
  is changed on purpose after M7 (D-0033); every benchmark, protocol, analysis and RSI-I file
  matches. tests/bench/test_bench_freeze.py passes.
- **GitHub Actions:** the install and harness-isolation failures are fixed in the workflow; two host-bound bitwise benchmark tests still fail on GitHub's CPUs (results/reports/m8d_report.md, GitHub section). A proposed runner-only deselection awaits the user's decision.
- **Follow-up pushes** (fast-forward, workflow and documentation only): 1fa4884e5f, e628482eca, and the report commit.
