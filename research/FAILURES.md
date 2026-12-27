# Failures and negative results

Every failed attempt, broken run or refuted idea is recorded here with its run ID. Never delete entries.

- F-0001 · 2026-12-26 · M0 sandbox · First isolation design (single `unshare -r -m` + tmpfs mask over `~/sindy_private`) was bypassable: inside the namespace the worker is namespace-root and `umount ~/sindy_private` revealed the dummy fixture (`cat` printed `HARMLESS-DUMMY-HIDDEN-FIXTURE`). Fix: exec the worker in a nested user+mount namespace, which locks inherited mounts; `umount` then fails ("not mounted") and the fixture stays hidden. Regression test: tests/harness/test_isolation.py::test_worker_cannot_unmask.
