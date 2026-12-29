# M8a follow-up F1: A4 + A5 re-evaluation and the pde_grid_X128 flag (preregistered)

frozen: true (frozen before any measured F1 run; its sha256 is logged as a decision event)

Authorization: the user's M8a follow-up instruction of 2026-12-28 ("re-evaluate A4 + A5 as a new
candidate against M7, A4 and A5 ... preregistered, randomized paired benchmarks with sufficient
repeats and host-load monitoring; investigate the previous pde_grid_X128 regression"). $0 budget,
local only, no controlled experiments, no sealed data, no push. The original M8a protocol
(research/m8a/M8A_PROTOCOL.md), its results and the A4 rejection (E0471) are unchanged; this is a new
protocol id, `m8a-F1`.

## 1. Arms (roots; each imports its own `src/sindy`)

| arm | branch / commit | src |
|---|---|---|
| M7 | `checkpoint/m7-frozen` a089e5cd (scratch worktree) | frozen M7 |
| A4 | `m8a/A4` 8e42b765 | A1 + A2 + A3 refactors, re-anchored controls |
| A5 | `m8a/A5` 03b3e914 (src = `rsi/continuous` head) | M7 + A5 |
| F1 | `m8a/F1-A4A5` 884956df = `rsi/continuous` + merge of `m8a/A4` | A4 + A5 (src = A4's 4 files + A5's 2 files; journal-only conflict) |

## 2. Correctness gates for F1 (unchanged M8a gates)
`sindy-bench/tools/m8a_evaluate.sh F1 <F1> <A5 root>`: G1 (Full suite, contract, API freeze, API JSON,
forbidden imports), G2 (bitwise vs the M7 v2 baselines, 4540 cases), complexity report, and the
original 5-round paired timing vs A5 (reported for continuity only).

## 3. Timing campaigns (tool `sindy-bench/tools/m8a_multiarm_perf.py`, analysis `m8a_multiarm_analyze.py`)
All on CPU 70 (SMT sibling 30), `OMP_NUM_THREADS=1`, `PYTHONHASHSEED=0`, standard profile, 2 warm-ups
+ 7 repeats per case in each process, the byte-identical perf tool in every arm (checked).
Run order: one sequential job, so no campaign overlaps the Full suite, the baselines or another campaign.
- **P (full profile):** 4 arms × 12 blocks, arm order per block from `default_rng(20261228)`.
- **Q (focused):** `--only pde_grid_X128 sweep_length_T4000`, 4 arms × 30 blocks, seed 20261229.
- **R (focused, ASLR off):** as Q with `setarch -R` (address-space randomization disabled per
  process), seed 20261230.
Host monitoring per run: sibling/CPU/host busy fractions from /proc/stat, load average before and after, CPU 70
frequency sampled every 0.5 s, and the top CPU consumers before the run.

## 4. Questions
- Q1: Is A4 (or F1) slower than M7 on pde_grid_X128 under randomized blocks? (P and Q)
- Q2: Is per-process time on pde_grid_X128 / sweep_length_T4000 bimodal, and does the slow-mode
  share differ by arm? (Q)
- Q3: Does disabling ASLR remove the bimodality or the arm difference? (R vs Q)
- Q4: Do sibling load or CPU frequency covary with time? (all campaigns)
- Q5: Across all 28 cases, how do F1, A4 and A5 compare with M7, and F1 with A5 (its parent)?

## 5. Analysis rules (fixed now)
- Per case and arm vs reference: per-block ratio of the per-process medians; point estimate =
  geometric mean; 95 % percentile bootstrap CI over blocks (10 000 resamples, seed 0); Wilcoxon
  signed-rank p on log ratios, Holm-adjusted over all (case, arm) pairs of a reference.
- `slower`: CI low > 1 and point ≥ 1.05. `faster`: CI high < 1 and point ≤ 0.95. Otherwise
  `no_detectable_change`. The original M8a rule is reported alongside for continuity.
- References: M7 (all arms) and A5 (F1's parent).
- Interference: a run is interfered if sibling busy > 0.10, host busy > 0.50, 1-min load > 20,
  or the run failed. Primary = all blocks; sensitivity = blocks without interfered runs. CPU
  frequency is a covariate, not an exclusion (pre-freeze smoke: under the ondemand governor the
  minimum sample is always the 0.8 GHz idle clock, so a minimum-frequency rule flagged every run;
  dropped before the freeze).
- Process modes (Q, R; interpreted only for the two focused cases, where arms are expected to have
  equal speed): slow-mode threshold = 1.2 × the 10th percentile of per-process medians pooled over
  arms; slow-mode share per arm; Fisher exact test vs M7.
- Interpretation of Q1, fixed now: if pde_grid_X128 is `no_detectable_change` for A4 and F1 vs M7
  in both P and Q, the E0471 flag is classified as a false positive of the 5-round rule under
  process-level variance. If it is `slower` in both, it is a real regression and is profiled. Mixed
  results are reported as unresolved.
- F1 disposition (recommendation only; merging is left to the user): eligible if G1 passes, G2 is
  bitwise, no case is `slower` vs A5 in the primary analysis of P, the M8a complexity rule holds vs
  A5 (target function cc −25 % or package SLOC/cc_sum −1 %, no protected regression), and no memory regression.

## 6. Records
results/m8a/F1/{eval, perf_P, perf_Q, perf_R} (raw perf.json per run, runs.jsonl, meta.json,
analysis/). Smoke runs of the tools (throwaway, scratch directory) are not evidence.
