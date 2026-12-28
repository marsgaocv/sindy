# Skill: testing (v1)
**Inputs:** the change and the capability it touches.
**Allowed:** add tests freely; never weaken or delete a frozen test to make a change pass.
**Checks:** `./h test --suite quick` (<1 min target) on every edit; `--suite standard` before promotion; `--suite full` (adds `slow` and `reference` tests) at milestone close; differential tests (`tests/differential`) through subprocess to the `sindy-ref` env only. Markers and measured times: docs/TESTING.md (mark a test `standard` when it does not belong in the quick suite).
**Output:** test IDs added, suite results with run/junit paths recorded in the journal.
