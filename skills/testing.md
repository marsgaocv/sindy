# Skill: testing (v1)
**Inputs:** the change and the capability it touches.
**Allowed:** add tests freely; never weaken or delete a frozen test to make a change pass.
**Checks:** `./h test --suite quick` (<1 min target) on every edit; `--suite standard` before promotion; differential tests (`tests/differential`) through subprocess to the `sindy-ref` env only.
**Output:** test IDs added, suite results with run/junit paths recorded in the journal.
