# M5 dispatch for SINDy

Read `MASTER_PLAN.md`, applicable repository instructions, `research/NEXT.md`, the M4 report, the current feature matrix and decisions D-0016 and D-0017. Resume the existing project. Use the established harness, journal, budgets, independent review and recovery procedures.

The owner authorizes uploading the verified M4 checkpoint to [marsgaocv/sindy](https://github.com/marsgaocv/sindy.git) and developing M5 locally. This supersedes earlier no-push instructions for the M4 upload only. Complete the steps below autonomously. Stop after M5, before M6, any M5 push or package release.

## 1. Publish and verify M4 before changing the code

1. Locate the existing local repository containing `work/m4` and `checkpoint/m4-verified`. Inspect status, remotes, the peeled tag commit and branch tip. The M4 report cites review commit `7a768fc1`. Confirm its relationship to the tag. If later commits exist, identify their purpose. Publish the verified tag commit only. Never move the tag to a later HEAD. Do not include uncommitted changes.
2. Confirm that the exact push destination is `https://github.com/marsgaocv/sindy.git` or its equivalent authenticated GitHub SSH URL. Add a separate remote if needed. Preserve unrelated remotes. Inspect remote HEAD, branches and tags. Treat failure to list remote refs as an access failure, never as proof of an empty remote.
3. Review the full history reachable from the tag, including large and previously deleted files. Keep credentials, private agent transcripts, restricted data, hidden evaluation material, environments, the upstream clone and bulky run artifacts off GitHub. Keep the 1.7 GB Q-08 raw data local. Share appropriate code, tests, small manifests, checksums, aggregate reports and reproduction instructions. Check workflows for unintended deployments. Never print secrets. If the verified history is unsafe to push, preserve it locally and report the exact category and affected paths. Do not rewrite history or silently substitute a different checkpoint.
4. For a genuinely empty remote, create `main` from the verified commit. For an existing remote, leave its default branch unchanged and publish to `work/m4`. If either target already exists at the intended commit, reuse it. If the branch conflicts, use an unused `import/m4-<short-sha>` branch. Push the exact `checkpoint/m4-verified` tag as well. Stop the upload on a conflicting tag. Use explicit refspecs, a dry run and an atomic push where supported. Never force-push, mirror, push unrelated refs or change repository visibility.
5. Fetch into a fresh temporary clone, compare the full remote branch SHA and peeled tag SHA with the local verified commit, then run the documented clean-install smoke test. Report the GitHub branch and tag links, full SHA and test result. Distinguish a successful upload from a failed smoke test. If authentication or publication is blocked, report it promptly and continue independent local M5 work after verifying the local baseline.

## 2. M5a — Test safe NumPy batching

Create `work/m5` from the verified M4 tag. Preserve scalar M4 as the correctness baseline. Commit the experiment protocol before measuring. Treat the proposed 8–16× as a hypothesis. The faster M4 prototype skipped rank checks.

- Start with equal-length independent STLSQ fits. Batch eligible operations and retain D-0016 per-member rank checks, error bounds, refinement, diagnostics and SVD fallback. Extend to shared support only if group selection remains identical. Preserve the ragged path and isolate failed members.
- Compare complete fits at B = 1, 32, 128 and 1,024 against the production loop. Cover well-conditioned, nearly singular, exactly rank-deficient and mixed batches. Check per-iteration support, coefficients, predictions, rank, solver status and trajectory permutation. Include the original adversarial suite and threshold-boundary cases.
- Report paired end-to-end medians, variability, peak memory and added complexity. Promote only validated gains. Keep the scalar path if the change fails numerically or adds unjustified cost. Continue M5 regardless of the optimization outcome. Defer Torch.

## 3. M5b — Deliver the planned PDE capabilities

- Implement DAT-09/10 with explicit time, space, channel and batch axes. Verify manufactured fields under axis permutations, grid refinement and applicable boundary conditions. Test a deliberate space/time swap. Add periodic and spectral derivatives.
- Deliver strong and weak PDE libraries and grid-shaped predictions. Verify term naming, coefficients, signs, physical units and weak integration windows. Never cross trajectory or split boundaries.
- Recover a known 1D Burgers equation and demonstrate a 2D reaction–diffusion case. Exercise shared, independent and shared-support modes on PDE data. Verify independent fits against separate runs and shared support against known varying coefficients. Compare strong and weak forms under matched clean and noisy observations. Report support, coefficient error, applicable forecast metrics, runtime and peak memory. Distinguish field derivatives from integrated state forecasts.

## 4. M5c — Finish variants and review

Deliver equality-constrained SR3 with feasibility checks, weighted SR3, ensembles, parameterized libraries and selective STLSQ thresholding. Keep inequality constraints and deferred methods in benchmark adapters. Revisit implicit models as a scope decision. Preserve NumPy/SciPy as the core. Resolve the three pending upstream tests and three M4 minor items. Test off-grid control jumps against an independent reference and document RK4 limitations.

Update the compatibility matrix and account for all 671 upstream tests by outcome. Run Quick, Standard and the M5 milestone suite. Preserve paired M3/M4 regressions, per-system results, code size, complexity, negative controls, failures and review interventions. Re-review fixes independently before tagging a verified local M5 checkpoint.

## 5. Separate Q-08 follow-up

Keep D-0017, current defaults and compatibility semantics unchanged. Preregister this study independently of M5 acceptance. Run it within existing compute limits without delaying the PDE work.

Hold the normalized design, threshold units, data splits and solver fixed. For nonzero feature columns, let D contain their original L2 norms and let z denote coefficients on the normalized design. Compare ridge penalties α||z||² and α||D⁻¹z||². Include α = 0 as a shared negative control. Verify the second formulation against regression in original coordinates with equivalent threshold transformations. Tune both α and the threshold jointly on validation data with equal search budgets and scale-appropriate ranges. Report paired recovery, forecast error and uncertainty on fresh development cases. Keep final and hidden tests sealed.

## Handoff

Report upload verification first. Then provide the M5 gate checklist, scalar-versus-batched evidence, PDE and variant results, remaining gaps, independent review verdict, separate Q-08 status and M6 proposal. State what remains local. Do not mark pending work as verified.
