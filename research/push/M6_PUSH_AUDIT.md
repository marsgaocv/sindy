# M6 push audit (2026-12-28)

Authorized by the user (message after the end-of-M6 report): push `checkpoint/m6-verified` to the
public repository github.com/marsgaocv/sindy as `main`, after reconciling reviewer commit 639c4da1
with the tag 2642ffe1. Never force-push.

## Reconciliation 639c4da1 → 2642ffe1
- 639c4da1 is an ancestor of 2642ffe1. Post-sign-off commits: 353c71bd (re-review fixes N-1..N-4,
  nits, Addendum C), f6ee5de0 (ENS-04 test links, D-0028, ledger, snapshot), 2642ffe1 (CI record).
- Independent post-sign-off check by the same reviewer: research/upstream/reviews/M6-postcheck.md
  (commit 39fefff5, after the tag; not part of the push): OK, 2 nits (this audit records the push;
  39fefff5 is reconciled here and pushed with the next authorized checkpoint).
- Full suite at 2642ffe1: 854 passed, 1 skipped (sklearn-only), 413.8 s.

## Outgoing history audit (github/main 477beadc .. 2642ffe1)
- 42 commits, all author/committer `mars <user email accepted public by the user, option B>`.
- 2,749 new blobs, 29.8 MB; largest 0.54 MB. No .npz/.npy/.pkl artefacts (bulk M6c arrays are
  gitignored; checksums committed). Compressed replay logs (.gz) are run evidence.
- Secret patterns (private keys, GitHub/AWS/OpenAI/Slack tokens, key/password/token assignments):
  none (one hit is the audit table of the harness's own forbidden-key list).
- `sindy_private` contents: none. Home paths: `/home/mars` (accepted earlier) and one conda build
  path `/home/task_…/croot/pip…` in pip freeze lines (already public since M4/M5).
- No history rewrite; fast-forward only (`git merge-base --is-ancestor` checked).

## Push and verification
- `main`: 477beadc..2642ffe1 (fast-forward); new tag `checkpoint/m6-verified` (tag object 4450a7cb
  → 2642ffe1).
- Fresh clone: HEAD = checkpoint/m6-verified = 2642ffe1; m5 = 477beadc; m4 = e1dcbe33; `git fsck`
  clean; `./h ci` in the clone: validate PASS, Quick PASS.
- SSH used the temporary per-command override (`GIT_SSH_COMMAND` with `-F /dev/null`); the global
  ~/.ssh/config was not modified.
