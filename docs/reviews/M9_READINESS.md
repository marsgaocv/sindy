# M9 benchmark readiness (2026-12-31)

M9 (MASTER_PLAN §4): freeze release candidates, run the full comparison, and obtain an independent
final evaluation, with paired per-system results, uncertainty, failure counts, tuning costs,
coverage and limitations; reproduce the headline results from a clean environment. **M9 has not
started. No sealed data has been generated or read.**

## 1. What is ready
| Item | State |
|---|---|
| Package | API v2 with E1 tuning defaults; Full suite, negative controls, independent reviews; CI green on GitHub (cross-platform numerics diagnosed, D-0042) |
| Benchmark protocol | SINDy-Bench protocol v2 frozen at M7 (scoring, failure policy, statistics, timing, code counts) |
| Development baselines | 4 settings over every declared development case (seeds 7001–7005, 6,720 instances): default and PySINDy reference from M7; selected and history re-frozen for E1 (FREEZE_MANIFEST_v3) |
| Change control | Freeze manifests v1, v2 (M7) and v3 (E1); the untuned default is bitwise identical to M7; protocol amendment `docs/bench/SINDY_BENCH_PROTOCOL_v2_AMENDMENT_E1.md` redefines the selected setting (the frozen protocol text still describes the derivative criterion), clarified by `docs/bench/E1_AMENDMENT_ERRATA.md`; E1 independently re-reviewed (verified) |
| Harness | Sandboxed workers, `purpose: test` refused outside custody, resumable runs, journals |

## 2. Gaps before M9 can start
**Blocking (need a decision or an outside party):**
1. **Independent custody.** Protocol §12 requires a custodian to draw the final test seeds and
   hold the hidden evaluation, with a runner the development agent cannot read. None exists.
   `/home/mars/sindy_private` is only an access-boundary test fixture, not sealed storage.
   Options: (a) you act as custodian on a separate account or machine; (b) a colleague does;
   (c) a separate isolated agent session with its own credentials. (a) is the simplest.
2. **Hidden transfer evaluation is undefined.** Which withheld systems, regimes, sizes or hardware
   it covers has not been specified (it must be written by the custodian, not by the developer).
3. **Release-candidate freeze.** Tag the candidate commit and add its package hashes to a final
   manifest before any sealed run (protocol §12).
4. **Cross-host policy.** Bitwise reproduction holds on the reference host only (glibc 2.27,
   OpenBLAS kernel). Decide whether the M9 clean-environment reproduction runs on this host
   (bitwise) or elsewhere with a stated tolerance (recommended: this host for the headline run,
   plus a tolerance-checked rerun in a clean container).

**Scope gaps (M9 can run, but the paper must state them):**
5. **RSI-I controlled trials (M8) were not run.** No claims about agentic improvement can be made
   from M9. The package comparison itself does not depend on them.
6. **No tuned PySINDy arm.** The selected setting is the package only; PySINDy appears untuned.
7. **PDE forecasting** is unsupported in the benchmark; KdV and Kuramoto–Sivashinsky have no
   weak-form cases; no invariant statistics for chaotic systems; no experimental dataset.
8. **Partial observation.** Tuned delay models trail a linear AR(8) baseline on x-only data
   (relative error 0.98 vs 0.36): an open research question (Q-PO-1), expected to show in the
   history results.
9. **Open defaults.** The weak-form ridge default (α = 0.05) is kept although automatic α (or
   α = 0) with a truth-free threshold recovered 18 points more exact supports (M8f Phase D); longer
   horizons for `lags="auto"` stay opt-in. Decide before the candidate freeze, or freeze as is.
10. **M7 re-review conditions** that bind RSI-I (design v1.1, isolated-core timing baseline) are
    still open; the timing baseline also matters for any M9 performance claim.

## 3. Compute estimate (local, $0)
Measured on this host (80 logical CPUs), 8 concurrent workers per run:

| run (5 development seeds) | wall | worker-hours (≈ wall × 8) |
|---|---|---|
| default | 22 min | 2.9 |
| selected (E1, measured round 3) | ~35 min | ~4.7 |
| history (E1, measured round 3) | ~35 min | ~4.7 |
| PySINDy reference | 99 min | 13.2 |
| **all four, concurrently** | **≈ 1.7 h** | **≈ 25** |

- **Final seeds:** cost scales with the number of seeds per row. With 10 final seeds per row
  (twice the development panel): about 50 CPU-hours, about 3.5 h wall at 8 jobs per run, or about
  1.5 h at 24 jobs per run if the host is quiet.
- **Clean-environment reproduction** of the headline results: the same again (about 50 CPU-hours).
- **Hidden transfer cases:** unknown until defined; budget 10–30 CPU-hours.
- **Timing protocol** (10 repeats × 3 windows on isolated cores): about 3–5 h wall, single core.
- **Total:** about 120–150 CPU-hours, roughly 1–2 days of wall time including reviews. No GPU and no
  paid compute. Agent tokens: custody setup, analysis and two independent reviews, roughly 0.5–1 M
  tokens on the existing subscription.

## 4. Recommended order
1. Settle the custody arrangement and the hidden-evaluation scope (you).
2. Decide the open defaults (item 9) and the cross-host policy (item 4).
3. Tag the release candidate; write the final manifest with candidate hashes.
4. The custodian draws final seeds and writes `purpose: test` protocols; runs them in custody.
5. Analysis per the frozen protocol (per-system first, Holm-corrected contrasts), independent
   review, clean-environment reproduction.
