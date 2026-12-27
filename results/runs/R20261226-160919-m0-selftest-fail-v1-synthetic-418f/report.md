# Run report R20261226-160919-m0-selftest-fail-v1-synthetic-418f

- protocol: `m0-selftest-fail-v1` sha256 `5a3566b22538`
- adapter: `synthetic` env `sindy-dev` freeze `26747457afa514f9`
- code: `{'commit': '933099342e53a0b1922b5b424f19684c82961c5b', 'dirty': True, 'dirty_hash': '00ea093f19da00a9', 'branch': 'work/m0-m2'}`
- state: `completed_with_failures` counts `{'completed': 1, 'failed': 2}`

| case | status | metrics | reason |
|---|---|---|---|
| synthetic_crash/selftest/s1/r0 | failed | t.harness_wall_s=0.1907 | worker exited 7 without result; stderr tail:  |
| synthetic_fail/selftest/s1/r0 | failed | t.worker_total_s=0.004458, t.harness_wall_s=0.1753 | RuntimeError: deliberate synthetic failure |
| synthetic_ok/selftest/s1/r0 | completed | value=0.7774, seed=1, t.worker_total_s=0.0001821, t.harness_wall_s=0.1562 |  |
