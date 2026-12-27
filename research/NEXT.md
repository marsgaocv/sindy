# Next

Active milestone: M2 (backend pilot running via `experiments/m2_run_all.sh`).
Open jobs: pilot driver (sequential runs; see `./h status`). FEATURE_MATRIX v1.1 revision (agent).
Next command after the driver finishes:
  `~/anaconda3/envs/sindy-dev/bin/python prototypes/backend_pilot/analyze.py <run ids...>` then write
  docs/backend/M2_DECISION.md against docs/backend/M2_PREREGISTRATION.md, then `./h bench --protocol
  experiments/m2-pilot-ref-v1.yaml --adapter reference`.
Then STOP: the end-of-M2 report goes to the user; M3 requires their approval.
