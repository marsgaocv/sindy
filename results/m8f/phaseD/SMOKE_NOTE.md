# M8f Phase D smoke note

Run after the freeze (commit dd28185097), on throwaway seeds 9907–9909, all 4 systems,
8 workers: `m8f_d_study.py smoke --seeds 9907-9909 --workers 8`. Output kept outside the tree
(scratchpad, not evidence); `cases.jsonl.gz` sha256 c13aa7fa569cdfa6a80a8cbf0d4657292462c3cf1c56c85f6e5fd3a2c271c914.

Pipeline checks only (outcome metrics were not tabulated or inspected):
* 12/12 jobs, 960 rows (240 cases × 4 arms), 0 failures, clean tree (`git_dirty: false`).
* Candidate budget as specified: 33 per fixed arm, 198 for A_auto.
* Cost: 28 s wall, 161 CPU-s (child user time) → about 27 CPU-min expected for 30 seeds.
  Median selection time 34 ms (fixed arms) vs 202 ms (A_auto) per case.

No code, constant or rule changed after the smoke run.
