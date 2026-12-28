# M5 upload: reconciliation, privacy audit, push and fresh-clone verification

Authorization: user, 2026-12-27 ("I accept M5 and authorize the verified M5 checkpoint to be pushed
to our public GitHub repository … reconcile the reviewer-approved commit c6deec59 with the
checkpoint tag 477beadc … Never force-push"). The repository is public; the owner accepted that the
commit email is public (option B, M4 upload).

## Reconciliation: reviewer-approved c6deec59 vs tag commit 477beadc

`checkpoint/m5-verified` is an annotated tag (object 08ab246b) on 477beadc. The commits after
c6deec59 are:

| commit | content |
|---|---|
| e6082435 | evidence only: run records, replay 20261227-203946, reports, junit, response |
| d40c4d15 | the second re-review file (verdict "verified" at c6deec59) |
| 707e5db2 | docs (variants.md, pde.md) and **one docstring** in src/sindy/optimizers.py (`_violated`) |
| 477beadc | records: DECISIONS D-0025, PROGRESS, NEXT, trajectory snapshot |

- **Code paths** (`git diff c6deec59..477beadc -- src tests sindy-bench harness experiments
  prototypes examples pyproject.toml pytest.ini`): only `src/sindy/optimizers.py`, 4 lines, all
  inside the `_violated` docstring. The ASTs of that file at c6deec59 and 477beadc are identical
  once docstrings are removed (checked with `ast.dump`).
- **Tests at 477beadc:** `./h test --suite full`: 724 passed, 1 skipped (the sklearn-gated test).
  That is the same count as at c6deec59 (results/tests/20261227-204941-full.xml), and the quick CI
  passes. So the tag is the reviewer-approved code plus records and documentation, and it is tested.

## Audit of the outgoing range e1dcbe33..477beadc (55 commits, fast-forward of `main`)

New blobs: 24,166 (243 MB raw). Every new blob was exported and scanned.

| category | result |
|---|---|
| credentials / keys / tokens | none. The one pattern hit (`github_pat_`) is the pattern list inside research/push/M4_PUSH_AUDIT.md |
| secret-like assignments (api_key / password / secret / token = "…") | none |
| emails in file contents | none (hits are `@pytest…` decorators and `git@github.com`) |
| commit / tag identity | the owner's email on all 55 commits and on the tag (accepted, option B) |
| other local accounts | none of the 56 other local usernames of 4 or more characters. Of the 5 shorter names, only `zi` matches, as a variable in tests/sindy/test_m5c_weighted.py. Control string `rackjesh` found in 54 files, so the scan works |
| home paths | only `/home/mars` (run provenance); no other `/home/*` or `/Users/*` |
| private / hidden data | not committed. The private directory is only named in isolation records (DECISIONS, FAILURES, sandbox.py, Q08B protocol); the M0 canary string appears only in FAILURES.md F-0001 (both were already public with M4) |
| agent transcripts / gitlinks | none (no mode-160000 entries in any outgoing commit) |
| deletions | none |
| workflows | `.github/` unchanged |
| bulky files | largest new file 2.6 MB (Q-08b run config.json). Committed `.npz` artifacts are small (M4/M3 differential runs); the large M5 `.npz` data (Q-08b, M5b, M5c) stays gitignored with checksums |

## Push

- Remote before: `HEAD`, `main` and `checkpoint/m4-verified` all at e1dcbe33.
- SSH workaround without any config change: `GIT_SSH_COMMAND="ssh -F /dev/null -i ~/.ssh/id_ed25519
  -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes"`.
- Dry run, then `git push --atomic github 477beadc…:refs/heads/main
  refs/tags/checkpoint/m5-verified:refs/tags/checkpoint/m5-verified`. Result: `e1dcbe33..477beadc`
  on main (fast-forward) and a new tag. No force, no other refs.
- Remote after: `HEAD` and `main` = 477beadce3b0c90fbc54d755466c7494498b727e;
  `checkpoint/m5-verified` = tag 08ab246b → 477beadc; `checkpoint/m4-verified` unchanged (e1dcbe33).

## Fresh-clone verification (clone under /tmp, scratch directory)

- HEAD and `checkpoint/m5-verified^{commit}` = 477beadc; `checkpoint/m4-verified` = e1dcbe33;
  139 commits; `git fsck --full` clean; `git ls-tree -r` identical to the local 477beadc.
- Clean-install gate (`research/m3/clean_install_gate.py`): **passed** (wheel built, quickstart ok,
  tutorial_1 stdout identical). Copy: `results/install_gate/20261228T060044Z-fresh-clone-m5/`.
- `./h ci` in the clone. The first run had 724 passed, 1 skipped, **1 failed**:
  `tests/harness/test_runner.py::test_concurrent_resumes_are_serialized`, junit kept as
  `ci-first-run-flaky-quick.xml`. A direct pytest run of the same suite passed 724, and the test
  then passed 15/15 in the clone and 15/15 in the working tree. The second `./h ci` run passed.
  Cause: a race in the test, not in the harness (F-0018). Fixed on work/m6.
- This clone sits outside `$HOME`, so the sandbox test now passes there (F-0014 fix confirmed).
