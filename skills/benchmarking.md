# Skill: benchmarking (v1)
**Inputs:** a protocol YAML under `experiments/` (schema `harness/schemas.py::PROTOCOL`).
**Allowed:** create new protocol IDs; run within `experiments/budget.yaml`.
**Forbidden:** editing a `frozen: true` protocol, oracle-selected production settings, touching test-purpose protocols, dropping hard systems.
**Checks:** estimate cost before scheduling; idle GPUs only; record every case including failures; never substitute cached timings for fresh replicates.
**Output:** run ID, `report.md`, manifest hash, and a line in `research/PROGRESS.md` or the relevant study doc.
