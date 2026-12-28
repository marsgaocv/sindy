"""Root-cause labels for `failure` rows (reviewed by hand against the test bodies, 2026-12-27).

Each rule: (regex over "nodeid | crash | message | reason", root cause, category, what is needed).
Categories: (a) candidate bug, (b) compat-layer gap within M3 scope, (c) documented convention
difference, (d) test depends on upstream internals. First match wins; unmatched rows are
reported as "UNDIAGNOSED" so a new failure mode is never silently folded into an old one.
"""
import re

RULES = [
    (r"bridge placeholder: pysindy\.utils\.get_(prox|regularization)",
     "pysindy.utils.get_prox / get_regularization not exposed", "b",
     "compat: export get_prox(name)->f(x, lam) and get_regularization(name)->f(x, lam) for "
     "l0/l1/l2 and weighted_l0/l1/l2 (UTL-09, native prox already exists in optimizers.py); "
     "ValueError on a lam whose shape does not match x"),
    (r"spurious pass .*BaseDifferentiation|spurious pass .*BaseFeatureLibrary",
     "abstract base classes not exposed (test passed only because a placeholder raised)", "b",
     "compat: export BaseDifferentiation (._differentiate raises NotImplementedError) and "
     "BaseFeatureLibrary (abstract fit/transform/get_feature_names raise NotImplementedError)"),
    (r"test_generalized_library_bad_parameters\[params0\]",
     "GeneralizedLibrary(libraries=[]) accepted", "b",
     "compat GeneralizedLibrary/ConcatLibrary: raise ValueError for an empty library list"),
    (r"GeneralizedLibrary with tensor_array",
     "GeneralizedLibrary(tensor_array / inputs_per_library) refused", "b",
     "needs LIB-04 tensoring (native-M4) plus inputs_per_library column selection; the M3 link "
     "(LIB-05 only) under-states the dependency: relink to LIB-04 or implement in M4"),
    (r"test_change_in_data_shape",
     "library.transform does not check the fitted input width", "b",
     "compat _Lib.transform: ValueError when x.shape[1] != n_features_in_"),
    (r"shapes \(\d+, 1\), \(\d+,\) mismatch",
     "differentiation of 1-D input returns (n, 1) instead of (n,)", "b",
     "compat FiniteDifference/SmoothedFiniteDifference.__call__: return the input's shape "
     "(ravel the result when x.ndim == 1)"),
    (r"smoothed_x_",
     "differentiation methods do not set smoothed_x_", "b",
     "compat __call__ must set self.smoothed_x_ (FD: x; SFD: smoothed x, or x when "
     "save_smooth=False), same shape as x (DIF-01/DIF-09)"),
    (r"has no attribute 'size'",
     "library.size attribute missing", "b",
     "compat _Lib: property size -> n_output_features_ (raise if not fitted)"),
    (r"unknown regularizer 'l3'",
     "unknown SR3 regularizer raises ValueError, upstream NotImplementedError", "b",
     "compat SR3: raise NotImplementedError for an unsupported regularizer name"),
    (r"DID NOT WARN\. No warnings of type \(<class 'UserWarning'>",
     "no warning when the threshold removes every term", "b",
     "warn (UserWarning) when STLSQ eliminates all coefficients; the native status message "
     "exists but is not surfaced as a warning"),
    (r"AxisError: axis 1 is out of bounds",
     "score(x_dot=1-D) crashes", "a",
     "compat SINDy._score_parts: promote a 1-D x_dot to (n, 1) like x"),
    (r"__sklearn_tags__",
     "sklearn check_is_fitted / estimator protocol unsupported", "c",
     "documented difference (no scikit-learn estimator API, Q-04/INT-01); passing needs "
     "BaseEstimator-compatible classes"),
    (r"NotFittedError|library is not fitted|has no attribute 'ind_'|has no attribute 'coef_'",
     "not-fitted errors are not sklearn.exceptions.NotFittedError", "c",
     "candidate raises sindy.model.NotFittedError / ValueError / AttributeError; upstream tests "
     "require the sklearn class (only satisfiable by importing scikit-learn). Libraries also do "
     "not track fitted state before transform (b)"),
    (r"max_iter must be a positive integer, got 0",
     "max_iter = 0 assigned after construction is rejected", "c",
     "documented convention difference (compat docstring, OPT-02 / OP-B-7): upstream validates "
     "max_iter only in the constructor and then only warns about non-convergence"),
    (r"ConvergenceWarning",
     "no ConvergenceWarning at max_iter", "c",
     "candidate reports max_iter in status, emits no warning; upstream expects "
     "sklearn.exceptions.ConvergenceWarning"),
    (r"with a grid where a pointwise library is needed",
     "PDELibrary / WeakPDELibrary inside a GeneralizedLibrary (composite field libraries)", "b",
     "native: a composite field library (concatenation of PDE libraries and pointwise libraries "
     "on one grid, strong and weak) that sindy.pde.fit_fields can evaluate; the compat layer "
     "then maps GeneralizedLibrary onto it (PDE-01/PDE-08 with LIB-05)"),
    (r"window at sample \d+ has \d+ points, fewer than order",
     "SavitzkyGolay refuses windows with fewer than order + 1 points", "c",
     "documented convention difference (compat docstring, DIF-13; M4 CI-6): upstream's "
     "derivative package fits an underdetermined local polynomial"),
    (r"test_bad_t\[",
     "a Python list of sample times is accepted (deliberate, DAT-03)", "c",
     "documented convention difference (compat docstring; upstream rejects list t, CA-5.8). "
     "Checked at M5: t='1', t=-1 and a short t raise ValueError, with and without u (M4 CI-2 "
     "fixed); the assertion that fails is `model.fit(x, list(t))`"),
    (r"_combinations",
     "PolynomialLibrary._combinations (private static) used by the test", "d",
     "test exercises an upstream private helper"),
    (r"test_fit\[(STLSQ|SR3|ConstrainedSR3|DummyLinearModel)\].*WrappedOptimizer",
     "WrappedOptimizer around a native optimizer or a plain linear model refused", "b",
     "compat WrappedOptimizer: accept any object with fit/coef_ (native compat optimizers "
     "unwrapped to their native config; plain linear models fitted per target), OPT-29; "
     "found by the M5 re-review (previously an exclusion via the compat refusal label)"),
    (r"test_bad_optimizers.*WrappedOptimizer\(DummyEmptyModel\)",
     "WrappedOptimizer(model without fit) raises NotImplementedError, not InvalidParameterError",
     "b", "compat WrappedOptimizer: validate the wrapped object (callable fit) and raise "
     "sklearn's InvalidParameterError-compatible ValueError first"),
    (r"test_normalize_columns.*_normalize_features",
     "test calls the private helper pysindy.optimizers.base._normalize_features", "d",
     "none (private upstream helper; native normalization is tested in tests/sindy)"),
]


def diagnose(row):
    text = " | ".join(str(row.get(k, "")) for k in ("nodeid", "crash", "message", "reason"))
    for pat, cause, cat, need in RULES:
        if re.search(pat, text):
            return {"root_cause": cause, "category": cat, "needed": need}
    return {"root_cause": "UNDIAGNOSED", "category": "?", "needed": ""}

# Notes on individual passes (reviewed by hand). A pass is still reported as `unchanged pass`;
# the note says when it carries no evidence about the candidate.
PASS_NOTES = {
    "test/test_sindyc.py::test_bad_control_input":
        "vacuous: `set(u)` on a 2-D ndarray raises TypeError inside the test body before "
        "SINDy.fit is called (same upstream); no candidate evidence",
}
