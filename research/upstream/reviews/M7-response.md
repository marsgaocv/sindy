# Lead response to the M7 re-review (research/upstream/reviews/M7-rereview.md, d52e7e08)

Verdict received: **VERIFIED**, with conditions. No blocker. Dispositions:

| Finding | Severity | Disposition |
|---|---|---|
| R2-1, R2-2 perf noise / claims from unstable timings | major | **Condition met in the report:** results/reports/m7_perf_baseline.md now states the timings are direction-only pilot measurements, not claims; the end-of-M7 report presents them that way. Diagnosis (SMT siblings, `ondemand` governor) and the N = 10 × ≥ 3-window baseline on isolated physical cores move to M8 stage 0 (H-8), before any margin is set. |
| R2-7 transfer pool 16 vs costed n 23/34 | major | **Deferred by condition:** RSI-I design v1.1 (versioned; v1 stays frozen) must resize the transfer pool or the transfer contrast before the M8 H-6 isolation review and before any pilot trial. Recorded in docs/plans/M8.md. |
| R2-8, R2-9 leak-scanner evasions; selective reads leave no trace | major | **Deferred by condition:** v1.1 scanner (decode base64/hex/UTF-16/32, decompress gzip/npz, scan bare repos, symlinks, > 64 MiB, stream-json transcripts, no `env/` allowlist) and an access-trace mechanism (audit of sealed-field reads in the sandbox) are H-6 requirements; a clean scan alone is not evidence of no leak. |
| R2-3 memory lower bounds | minor | Wording added in the perf report; tracemalloc deferred to H-8. |
| R2-4 OPT-16 frozen `native-M3` without evidence; INT-10 weak | minor | **Erratum, not changed in the frozen matrix:** OPT-16 (`coef_full_`, objective history) is not exposed natively or in compat (audit §441). It is listed as a known matrix erratum to be corrected in the first post-freeze matrix version (M8, through the continuous track's gates). INT-10 evidence carried with it. |
| R2-5 "Host load None / None" | minor | Fixed in the report text; renderer commit deferred to H-8. |
| R2-6 INT-03 tests skip silently without scikit-learn | minor | Recorded; public CI runs in sindy-dev (no sklearn). They run in the sindy-replay env; a CI job in that env is an M8 stage-0 item. |
| R2-10 RSI-I residuals (validator gaps, `patch_scope` note channel, infra-cause rule, task-pool feasibility) | minor | Into RSI-I v1.1 with R2-7..R2-9. |
| R2-11..R2-14 nits | nit | Frozen documents are not edited: protocol v2 §1 "32 trajectories" is superseded by its §9 V2-2 (256); the schema/continuous-track "candidate" headers and the missing `tools/rsi/**` hashes go into v1.1 and the v1.1 manifest; `--ignore-metadata` depth and arithmetic slips recorded. |
| R9 (round 1) partial, R11 deferred to H-1..H-8, R20 mostly open | — | As above; R20 items carried in NEXT.md. |

The tag `checkpoint/m7-frozen` is placed on the commit that adds this response.
