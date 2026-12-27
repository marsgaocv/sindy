## Excluded findings (out of scope)

Performance-only findings and pure style or convention issues with no wrong result:

- REF-0004, CA §6: `simulate` is about 86x slower than a direct `solve_ivp`, and `predict` has about 490x per-call overhead. Performance only; trajectories are bit-identical.
- LD §7, OP §7: PolynomialLibrary column loop (2.5–34x slower than sklearn); FD array-t gather (about 6x memory); weak-library per-cell loops; STLSQ repeated Gram formation (10–30x); EnsembleOptimizer without batching; cvxpy problems rebuilt each iteration. Performance only.
- CA §6 / main: scalar dt is converted to an array, which forces the slow FD path (about 7x). Performance. The correctness side of that change is BUG-0019.
- CA-5.13: control-array `simulate` returns `len(t)-1` rows. Deliberate and announced by a warning; a design choice, not a defect.
- CA-5.19, MOD-01: defaults are instantiated in `__init__`, and `fit` sets the non-underscore attribute `feature_names`. sklearn-convention style with no wrong result. The convention violations that do give wrong results are registered: BUG-0016, BUG-0047, BUG-0049.
- OP-B-19: threshold and penalty meaning depend on `normalize_columns`. The auditor calls it "not a bug per se". It is a documented-by-omission design choice, recorded here as a usability hazard for the package docs.
- LD-H6: `PolynomialLibrary(degree=0, include_bias=False)` gives an opaque error on a degenerate (empty) library. Error-message quality only.
- CA-5.18 (part): `kinematic_commonroad` has stub `f_steer`/`f_acc`, and `lorenz_u` is shape-coupled to `lorenz_control`. These are placeholder example utilities, not used by M3 or benchmarks. The mutable default `p=[...]` lists are never mutated, so they are harmless.
- TH 5.4: `simulate`'s mutable default `integrator_kws` dict is never mutated. Style.
- TH §2.5: the spectral-norm "RMSE" and AIC_c in the external benchmark-paper code. Not part of the `pysindy` package.
- OP-B-12d: cvxpy is a de facto hard import for ConstrainedSR3 even for equality-only use. Packaging, not a wrong result.
- OP-E7 / B-15 (part): the Gurobi pip licence caps model size. Environment limit.
- DSC-01 (no `complexity` on DiscreteSINDy), DSC-05 (`score` argument order differs from SINDy), LIB-12 (`include_interation` typo), LIB-01 (not an ABC), UTL-08 (wrong return annotation), UTL-12 (dead code), DAT-06 (`t` required even with `x_dot`): API design, typos or dead code with no wrong result.

## Hypotheses not entered (HYP in the audits, no reproducer yet)

CA-5.16 (absolute 1e-14 support threshold); CA-5.17 (cubic `interp1d` extrapolation of `u`);
LD-H1 (tensor product of two weak libraries is invalid); LD-H2 (weak cells use the global RNG,
so downstream reproducibility suffers); LD-H3 (raw `x_dot` with a weak library); LD-H4
(non-closed multiindices); LD-H5 (curvilinear grids are treated as rectilinear); OP-B-24/25
(TrappingSR3 A-step eigenbasis and penalty scaling); OP-B-26 (normal-equation conditioning:
relevant to the M3 requirement "do not rely exclusively on normal equations", and BUG-0020
shows that the warnings that would reveal it are suppressed); OP-B-27 (SR3 absolute stopping
tolerance); TH:467a8ca (v2.1.0 PDE `predict` reshaped by the fitted grid). These are
candidates for a later pass.
