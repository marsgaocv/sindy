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
   - Hénon (exact polynomial map, chaotic): reference-ensemble trajectory train k=0 first differs
     at iteration 189, in `sq = z0**2` (here `0x1.70f47fcbb69b4p+0`, reference
     `0x1.70f47fcbb69b3p+0`; the correctly rounded `z0*z0` gives `...b3`). With Lyapunov exponent
     about 0.42 per step, the trajectory then decorrelates.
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
- `tests/bench/_numerics.py` fingerprints the numerical environment: NumPy/SciPy versions, a hash
  of libm results on the scalar and array paths the generators use, and a hash of BLAS products
  plus a short DOP853 integration. `tests/bench/data/numerics_reference.json` holds the reference
  host's fingerprint. The fingerprint detects both layers: a forced Haswell or Zen kernel and
  glibc 2.43 are each reported as non-reference.
- **Reference environment:** both tests assert exactly what they asserted before (bitwise hash;
  rtol 1e-12).
- **Any other environment:** a cross-platform check runs instead of being skipped. It is recorded
  as `numerics=cross-platform` in the JUnit properties.
  - Non-chaotic data: max |difference| / channel scale ≤ 1e-12 against the frozen seed-0 arrays.
    That is 20–40 times below the generators' own integration error and about 90 times above the
    largest platform difference observed.
  - Hénon data: every stored state and next state must be an orbit of the exact map
    (a=1.4, b=0.3) to 1e-14, with the time axis exact. Pointwise agreement is not a meaningful
    requirement for a chaotic map under a 1-ulp perturbation.
  - Chaotic reference scale (Hénon): rtol = 4 bootstrap SE = 5.2e-3. Another libm re-draws part
    of the chaotic ensemble, so the scale is a new Monte Carlo estimate of the same attractor
    statistic. Non-chaotic scales keep rtol 1e-12.
- The cross-platform reference arrays (`tests/bench/data/registry_fast_seed0_m6.npz`) are tied to
  the frozen data: a test asserts that they hash to the frozen M6 hashes.
- **Negative controls:** the cross-platform branch rejects ODE data scaled by 1 + 1e-9, and Hénon
  data generated with a = 1.4(1 + 1e-9). A slow test recomputes the 1.30e-3 standard error.
- **Guard:** on the reference host (`rackjesh`) the fingerprint must match, so the bitwise branch
  cannot silently turn into the tolerance branch there.

## Alternatives considered
- **Skip on the runner (the earlier patch, `results/m8d/proposed_ci_deselect_host_bound.patch`):**
  rejected; it removes the check instead of adapting it.
- **Run CI in a glibc 2.27 container:** would reproduce libm bitwise, but `actions/checkout`
  (Node 24) does not run on glibc 2.27, and a non-AVX-512 runner would still pick a different BLAS
  kernel. Bitwise equality would depend on which runner hardware GitHub assigns. Not adopted.
- **Change the generators to use `z*z` and correctly rounded functions:** that would change
  frozen M7 files. Not done; noted for any future generator version.
