# M8d follow-up: why two bitwise tests fail on GitHub Actions

Status: diagnosed and fixed (D-0042). Frozen generators, reference-scale code and table are unchanged.

## Symptom
On every GitHub-hosted run, two tests failed. Everything else in the Quick suite passed.
- `test_m7_registry::test_existing_fast_systems_bit_identical_to_m6_tag`: the data hashes
  differ for `hopf_mu`, `pendulum`, `forced_oscillator` and `henon`. `oscillator` and `lorenz`
  are identical.
- `test_bench_v2::test_reference_scale_table_reproduces_and_covers_the_catalog`: the Hénon
  reference scale is 0.7215468 on the runner against 0.7213951 in the table (relative 2.1e-4,
  against a required rtol of 1e-12).

## Root cause: two platform layers
The cause is not unspecified "floating-point noise". Each layer was isolated with a probe run on
the runner (`ci_diag/*.py`, run on the temporary branch `diag/ci-numerics`; the outputs are in
`ci_diag/*annotations.txt`).

| | Reference host | GitHub runners observed |
|---|---|---|
| CPU | Xeon Gold 6230 (AVX-512) | Xeon 6975P-C; AMD EPYC 9V74 (both AVX-512) |
| glibc (libm) | **2.27** | **2.43** |
| NumPy / SciPy wheels | 2.4.6 / 1.17.1 (scipy-openblas 0.3.31) | the same |
| OpenBLAS kernel chosen | SkylakeX | SkylakeX on both |

1. **libm (the cause on these runners).** NumPy scalar `x**2` goes through C `pow`, and the
   generators call `sin`/`cos`; all of these come from the system glibc. Over 20,000 fixed inputs
   in [-30, 30], glibc 2.43 differs from glibc 2.27 in the last bit for 18 squares (`np.float64**2`),
   20 values of `pow(|x|, 1.5)`, 34 sines and 33 cosines. `exp` and `sqrt` were identical.
   In the two cases checked against exact arithmetic, **glibc 2.27 is correctly rounded and 2.43
   is not**. For x = -24.435271468597154, 2.27 returns x² with an error of 0.49995 ulp and 2.43
   with 0.50005 ulp. glibc 2.28 replaced the correctly rounded IBM `pow`/`exp`/`log`/`sin`
   implementations with faster ones accurate to about 0.52 ulp.
   - Hénon (exact polynomial map, chaotic): a 1-ulp difference in `z0**2` can be absorbed by the
     next rounding or survive and grow (Lyapunov exponent about 0.42 per step). Example of the
     first kind, seed-0 train k=0, iteration 189: `sq` = `0x1.70f47fcbb69b4p+0` on the runner and
     `...b3p+0` here, but `1 - a*sq` rounds to the same value, and that trajectory stays
     bit-identical. Example of the second kind: seed-0 train k=1 differs from row 112 onward. The
     reference-ensemble (seed 9999) scale moves by 2.1e-4. (Corrected after review m-1: an earlier
     draft attributed the divergence to the step-189 example.)
   - Confirmation without libm: a re-implementation of the Hénon spec that squares with `z0*z0`
     (pure IEEE-754 arithmetic) reproduces the frozen seed-0 hash and the stored reference scale
     bitwise. The frozen Hénon data are therefore exactly the correctly rounded orbit.
   - ODEs with `**2`, `sin` or `cos` in the right-hand side (hopf_mu, pendulum, forced_oscillator)
     change bits. `lorenz` (multiplications only) and `oscillator` do not.
2. **OpenBLAS kernel (latent).** SciPy's DOP853 stage sums call BLAS. OpenBLAS picks its kernels
   at runtime from the CPU. Forcing `OPENBLAS_CORETYPE=Haswell` or `Zen` on the reference host
   changes the hashes of lorenz, oscillator, hopf_mu, pendulum and forced_oscillator; on the
   runners the same forcing does the same. Both runners seen happened to select SkylakeX, but a
   runner without AVX-512 (e.g. EPYC 7763) would not.

## Size of the differences (glibc 2.43 runner against frozen seed-0 data)
| System | Max \|difference\| / channel scale | Generator's own integration error* |
|---|---|---|
| hopf_mu | 1.1e-15 | 3.6e-11 |
| pendulum | 4.8e-15 | 2.8e-11 |
| forced_oscillator | 1.1e-14 | 2.3e-11 |
| oscillator, lorenz | 0 (bit-identical) | — |
| henon | one of 5 trajectories diverges from step 112; every row is still an orbit of the exact map (residual 4.4e-16) | exact map |

*The difference between the default rtol=atol=1e-12 data and rtol=atol=1e-14 data, relative to
the channel scale.

The Hénon reference scale changes by 2.1e-4 relative. Its bootstrap standard error (2000 resamples
of the 256 reference trajectories) is 1.30e-3, so the change is 0.16 SE.

**Scientific impact: none on any result.** The non-chaotic data differ by about 1000 times less
than the generators' own accuracy. Benchmark scoring reads the stored reference-scale table and
never recomputes it. Chaotic data on another libm are an equally valid sample of the same system.

## Fix (tests only; nothing frozen changed)
- `tests/bench/_numerics.py` fingerprints the numerical environment:
  - NumPy/SciPy versions;
  - libm results on the scalar paths (`np.float64**2`, `math.pow`, scalar `np.sin`/`np.cos`) and
    array paths (sin, cos, exp) the generators use;
  - BLAS products plus a short DOP853 integration.

  `tests/bench/data/numerics_reference.json` holds the reference host's fingerprint. Both layers
  are detected: a forced Haswell or Zen kernel and glibc 2.43 each count as non-reference.
- **Reference environment:** both tests assert exactly what they asserted before (bitwise hash;
  rtol 1e-12).
- **Any other environment:** a cross-platform check runs instead of being skipped. It is recorded
  as `numerics=cross-platform` in the JUnit properties.
  - **Non-chaotic ODE data:** max |difference| / channel scale ≤ 1e-12 against the frozen seed-0
    arrays. That is 20–40 times below the generators' own integration error. Measured platform
    differences:

    | Platform | Largest difference |
    |---|---|
    | glibc 2.43 | 1.1e-14 |
    | Haswell/Zen kernel | 3.6e-14 |
    | Sandybridge kernel (pendulum) | 4.1e-13 |

    The Sandybridge margin is only 2.4×, but any miss fails loudly, never silently.
  - **Hénon data, no tolerance** (review M-1). `tests/bench/_henon_spec.py` re-implements the spec
    independently: a, b, burn-in, IC streams, split layout and the `generate()` wrapper are written
    out, not imported.
    1. With `z0*z0` it must hash to the frozen seed-0 data, on every platform.
    2. On non-reference platforms the generator must equal, bit for bit, the spec with `z0**2`,
       which uses the same libm.

    A wrong parameter, burn-in or seed stream is rejected.
  - **Hénon reference scale, no tolerance.** On every platform, the `z0*z0` spec must reproduce the
    stored table exactly. On non-reference platforms, `refscale.compute` must equal the `z0**2`
    spec's scale bit for bit. The oscillator scales keep rtol 1e-12.
- **Fixture:** the reference arrays (`tests/bench/data/registry_fast_seed0_m6.npz`) are tied to
  the frozen data; a test asserts they hash to the frozen M6 hashes.
- **Negative controls:**
  - ODE data scaled by 1 + 1e-9;
  - Hénon with a perturbed, a burn-in of 99, or seed 1;
  - a Hénon reference scale from another ensemble.
- **Guard:** on the reference host (`rackjesh`), or wherever `SINDY_REQUIRE_REFERENCE_NUMERICS=1`
  is set, the fingerprint must match, so the bitwise branch cannot silently turn into the
  cross-platform branch.
- **Reference-only test:** the slow exhaustive check (`test_every_existing_system_bit_identical_to_m6_tag`,
  all systems and seeds) is defined on the reference environment only. Elsewhere it fails with an
  explicit message and is never skipped. The GitHub CI job runs the Quick suite, which excludes it.
- **Review:** independent review of 9a48bf782b verified the diagnosis. Its one major finding (M-1,
  the weak Hénon branch) and minor findings m-1 to m-5 are addressed above. Re-review of d35ebf894a: verified; minor n-1 (scale check made exactly equal), n-3 (docstring wording) fixed, n-2 (the scale negative control tests the comparison, not the branch) accepted, because the always-run exact table test carries the guarantee.

## Third observation: the BLAS layer became active (run 52803013101, commit 212cece38a)
After the review fixes were verified, one GitHub run failed a test that had passed on the three
runs before it: `test_case_catalog::test_data_hashes_reproducible[oscillator/.../noise=0.05-7001]`.
Forcing the Haswell/Zen kernel on the reference host reproduces exactly this failure, and it is
the only data failure that kernel causes in the whole Quick suite. GitHub assigns runners with and
without AVX-512, so the latent OpenBLAS layer described above is real on CI.

The fix uses the same pattern. `tests/bench/data/catalog_quick_clean.npz` stores the reference
clean generator output of the two Quick-suite sample cases.
- **Every platform:** those arrays, through the unchanged `prepare` pipeline, must reproduce the
  catalog's `data_hash` and `input_hash` bit for bit. This ties the fixture to the catalog.
- **Non-reference platforms:** the local generator must match the stored arrays, within 1e-12 of
  the channel scale for the oscillator and through the exact spec route for Hénon. The pipeline
  then reproduces both hashes from them.

The Standard-only sample cases have no stored arrays, so off the reference environment they fail
with an explicit message (never skipped). The Standard and Full suites are reference-environment
suites; the Quick suite (CI) is the cross-platform one. A negative control rejects clean data
off by 1e-9 relative.

## Alternatives considered
- **Skip on the runner (the earlier patch, `results/m8d/proposed_ci_deselect_host_bound.patch`):**
  rejected; it removes the check instead of adapting it.
- **Run CI in a glibc 2.27 container:** would reproduce libm bitwise, but `actions/checkout`
  (Node 24) does not run on glibc 2.27, and a non-AVX-512 runner would still pick a different BLAS
  kernel. Bitwise equality would depend on which runner hardware GitHub assigns. Not adopted.
- **Change the generators to use `z*z` and correctly rounded functions:** that would change
  frozen M7 files. Not done; noted for any future generator version.

## M8f addendum: `lag_step` reference test (tests/sindy/test_m8f_lag_step.py)
Standard-suite test comparing the default `lag_step=1` against arrays recorded with the package
before `lag_step` existed (af9649b317). Bitwise on the reference environment (`is_reference()`).
Elsewhere, measured on the reference host with emulated OpenBLAS kernels (OMP/OpenBLAS 1 thread):

| Kernel | Worst key | max |got − ref| / channel scale |
|---|---|---|
| Haswell | `delay_simulate` | 3.29e-10 |
| Sandybridge | `auto_forecast` | 5.35e-10 |

200-step delay rollouts amplify ulp-level coefficient differences, so these sit above the 1e-12
catalog criterion. Criterion: 1e-8 of channel scale (~19x the worst case); report floats within
1e-8·|ref| + 1e-10 (largest measured: 1.6e-12 on a rollout score of 7.8e-12); discrete report
fields exact (identical under both kernels). Negative control: a 1e-7 perturbation of the reference
is rejected at the tolerance branch (9.5x–61x over the bound per array; `tuned_coef` is all zeros in
the reference and so cannot discriminate; `tuned_report` covers that case). Another libm
(glibc >= 2.28) not yet measured. Independently re-reviewed (research/upstream/reviews/M8f-A.md).
