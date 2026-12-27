# Next

State: M0–M4 verified (D-0018, tag checkpoint/m4-verified). **Waiting for the user: M5 not authorized; end-of-M4 report delivered.** Earlier (authorized 2026-12-27, D-0013..D-0015; plan docs/plans/M4.md),
branch `work/m4`. M5 NOT authorized. Backend NumPy/SciPy (D-0009); CONTRACTS-v0.4 (C5 amended, D-0016).

Done in M4 (evidence in the journal, E0114 onward):
- core paths: three trajectory modes, controls (linear/zoh/callable), DiscreteSINDy, irregular time, SavitzkyGolay,
  Tensor/Subset, threshold_units, sample weights, batched forecasts, io v2, compat + optional sklearn
- S1 D-0011 verification + margin gate + refinement (D-0016; results/reports/m4_d0011_verify.md, run 4)
- S2 Q-08 study merged (b3d3edf5), reproduced byte-identically by lead (E0150); D-0017 default unchanged
  (results/reports/m4_q08_study.md). Bulky npz artifacts are gitignored in
  results/runs/R20261227-125815-m4-q08-v1-q08_study-8e76/work (sha256 list results/reports/m4_q08_artifact_sha256.txt)
- S3 Torch: no Torch path in M4 (results/reports/m4_torch_bench.md); batched certified NumPy kernel = open decision
- S4 replay reconciliation (REPLAY_RECONCILIATION_M4.md + addendum; final replay results/replay/20261227-131315)
- S5 negative controls (14 oracles, 15 defects all detected, results/reports/m4_negative_controls.md)
- S6 differential (results/reports/m4_differential.md, 104 cases, all supports identical)
- independent review research/upstream/reviews/M4.md; fixes e7e2efc, a0e419e, 6dd556a

Open in M4:
- re-review by reviewer agent a74fd9a7d7878be5d (appends "Re-review" to reviews/M4.md). If the agent is gone after
  a session break, start a fresh independent reviewer with the same brief (fix commits e7e2efc..HEAD).
- after sign-off: PROGRESS M4 row, snapshot, `./h ci`, tag checkpoint/m4-verified, end-of-M4 report, STOP.
On resume: `./h ci`, then continue the open items above.
