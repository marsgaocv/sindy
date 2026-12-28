# M4 upload: privacy audit, push and fresh-clone verification

Authorization: user, 2026-12-27 (option B: the repository may be public and the owner's
email in commit metadata may be public; preserve history; temporary SSH workaround allowed).
Dispatch: M5_DISPATCH.md §1.

## Local state before the push
- `checkpoint/m4-verified` is a lightweight tag on commit
  `e1dcbe33687af911a6fcb1d6e5c9c997c1e6c7fa` (= `work/m4` tip). Its parent `7a768fc1` is the
  code the final re-review verified; `e1dcbe33` adds only ledger/records (PROGRESS, DECISIONS,
  NEXT, journal, review file, snapshot). No later commit was published; uncommitted changes: none.
- The tag never moved. A journal-only commit (8c2c5914) briefly landed on `work/m4` (git 2.17 has
  no `git switch`); `work/m5` was created at it and `work/m4` restored to `e1dcbe33` (D-0019).
- No remotes existed. Added `github` = `git@github.com:marsgaocv/sindy.git`.

## Audit of the full history reachable from the tag (84 commits, 22,020 blobs, 508 MB raw, 160 MB packed)
| Category | Result |
|---|---|
| Credentials / keys / tokens | none (patterns: private keys, `ghp_`, `github_pat_`, AWS keys, api_key/password/secret/token; hits are only the harness's forbidden-key list and `secrets.token_hex`) |
| Owner identity | commit author/committer email on all 84 commits (accepted by the owner, option B); no email in file contents |
| Other people's data | one third-party email and GitHub logins inside the archived public upstream issue dump `research/upstream/github/` (public GitHub API data of PySINDy) |
| Other local accounts | none of the 62 other local usernames appear (scan of the exported tree, validated with a control string) |
| Host / paths | host name `rackjesh` in 76 run/test records; `/home/mars/...` paths in run records; anaconda build paths in `envs/*.txt` (all accepted as environment provenance) |
| Private / hidden data | not committed. 17 files mention the private directory path; the M0 isolation test only checks a harmless dummy canary string |
| Agent transcripts | none committed. One gitlink entry `.claude/worktrees/agent-acf1c3b92cc49c8c2` (mode 160000, pointer to our own commit 02ed4f4c, no content) was added in bbfc6ce9 and deleted in 88fad121 |
| Deleted files | 5 paths: the gitlink above and 4 M1 comparator self-test outputs (harmless) |
| Environments / upstream clone | not committed (only lock files `envs/*.txt`); upstream clone lives outside the tree |
| Bulky artifacts | committed run artifacts exist in history (largest: six 20 MB M2-pilot `xi.npz`); all below GitHub's 100 MB limit. Kept because removing them requires a history rewrite, which the owner ruled out. The 1.7 GB Q-08 raw `.npz` data was never committed and stays local (checksums in `results/reports/m4_q08_artifact_sha256.txt`) |
| Workflows | `.github/workflows/ci.yml` runs the quick suite on push/PR; no deployment, secrets or publishing steps. It was never exercised remotely (D-0005) |

## Push
- Remote listing before the push: `git ls-remote` over authenticated SSH succeeded (exit 0) with no refs; the API reported the repository empty → genuinely empty → create `main`.
- SSH workaround (no config change): `GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes"` (the global `~/.ssh/config` has a macOS-only `UseKeychain` line that OpenSSH here rejects).
- Dry run, then: `git push --atomic github e1dcbe33…:refs/heads/main refs/tags/checkpoint/m4-verified:refs/tags/checkpoint/m4-verified` → 2 new refs. No force, no mirror, no other refs (the other checkpoint tags and all local branches stay local).

## Verification (fresh clones)
- Remote: `HEAD`, `refs/heads/main`, `refs/tags/checkpoint/m4-verified` all = `e1dcbe33687af911a6fcb1d6e5c9c997c1e6c7fa`; clone has 84 commits; `git fsck --full` clean.
- Clean-install gate (`research/m3/clean_install_gate.py`) run from the fresh clone: **passed** (wheel built, import uses only numpy/scipy/sindy, quickstart ok, tutorial_1 identical). Copy: `results/install_gate/20261228T003434Z-fresh-clone/`.
- `./h ci` in a fresh clone under `$HOME`: **526 passed, 1 skipped** (sklearn-gated), validate PASS.
- `./h ci` in a fresh clone under `/tmp`: 525 passed, **1 failed** (`test_worker_cannot_spoof_results_or_edit_code`): the sandbox makes `$HOME` read-only and therefore does not protect a checkout outside `$HOME`. Harness limitation, not a package defect; recorded as F-0014 and fixed on work/m5.
- After the push the GitHub API returned 404 for anonymous requests (the owner made the repository private, or it is otherwise not public); authenticated SSH access works.

Links: https://github.com/marsgaocv/sindy/tree/main ·
https://github.com/marsgaocv/sindy/releases/tag/checkpoint/m4-verified (tag page) ·
https://github.com/marsgaocv/sindy/commit/e1dcbe33687af911a6fcb1d6e5c9c997c1e6c7fa
