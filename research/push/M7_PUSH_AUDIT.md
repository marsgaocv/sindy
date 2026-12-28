# M7 push audit (2026-12-28)

Authorized by the user ("I approve M7. Push checkpoint/m7-frozen ... after the usual audit and
fresh-clone verification"). Pushed `checkpoint/m7-frozen` (a089e5cd) as `main` (fast-forward
2642ffe1..a089e5cd, 89 commits) and the tag. No force push, no history rewrite; temporary
per-command `GIT_SSH_COMMAND` (no change to ~/.ssh/config).

- Outgoing: 52,614 new blobs, 326 MB uncompressed (78,037 files under results/runs); largest blob
  7.7 MB (results/perf/m7-standard-v1-noise/run_00/data/sweep_length_T64000.npz).
- Secrets scan (keys, tokens, AWS/GitHub/Anthropic patterns) over the full diff incl. runs: 0 hits.
- Emails: none besides the git author metadata already accepted (option B, D-0019).
- Home paths: `/home/mars` and one conda build path `/home/task_…` (accepted earlier).
- `sindy_private`: path mentions only in documentation; no contents. Canary values: none in the
  repository (planted per trial by tools/rsi at trial time).
- Fresh clone (git@github.com:marsgaocv/sindy.git): HEAD = checkpoint/m7-frozen = a089e5cd;
  m4 e1dcbe33, m5 477beadc, m6 2642ffe1 unchanged; fsck clean; freeze_manifest_v2 --check: no
  differences; `./h ci` PASS.
