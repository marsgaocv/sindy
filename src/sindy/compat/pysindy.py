"""Small PySINDy-2.1.0-shaped layer over the native package (FEATURE_MATRIX PR-27, Q-02 (c)).

    from sindy.compat import pysindy as ps
    model = ps.SINDy(feature_library=ps.PolynomialLibrary(3), optimizer=ps.STLSQ(threshold=0.1))
    model.fit(X, t=dt); model.print()

Covered: SINDy and DiscreteSINDy fit / predict / simulate / score / coefficients / equations /
print / get_feature_names / complexity, with controls `u` and multiple trajectories;
PolynomialLibrary, FourierLibrary, CustomLibrary, IdentityLibrary, `+`, `*` / TensoredLibrary,
GeneralizedLibrary, ParameterizedLibrary; STLSQ (including sparse_ind), SR3 (including weighted
regularizers), ConstrainedSR3 (equality constraints), EnsembleOptimizer, WrappedOptimizer (sklearn Lasso on the
native Lasso; compat optimizers and other fit/coef_ regressors per target); reorder_constraints; FiniteDifference (uniform and
non-uniform t, periodic), SmoothedFiniteDifference, SINDyDerivative(kind="savitzky_golay"),
SpectralDerivative, each along any array axis; PDELibrary and WeakPDELibrary, with SINDy fit /
predict / score on PySINDy fields (*spatial, time, coord) (time axis -2), and the pooled
pointwise mode for plain libraries on >= 3-D arrays (DAT-10). The PDE parts are thin mappings
onto the native `sindy.pde` / `sindy.weak` API (docs/pde.md): PySINDy fields are transposed to
the native (time, *space, coord) layout and PySINDy grid arrays become a native `Grid`.
Everything else raises an error naming its capability ID.

Documented differences from PySINDy 2.1.0:
* arrays are plain float64 ndarrays (no AxesArray, UTL-01);
* `simulate` never truncates silently: on integrator failure it warns and pads with NaN;
* SINDy-v1 keywords raise TypeError with the v2 replacement (Q-03);
* scikit-learn is optional (Q-04, D-0014): when it is importable, the classes here derive from
  sklearn's BaseEstimator (get_params / set_params / clone / check_is_fitted work) and raise or
  emit subclasses of sklearn's NotFittedError and ConvergenceWarning; without it they are plain
  classes. The native package never imports scikit-learn;
* GeneralizedLibrary applies `exclude_libraries` to tensored libraries consistently in
  transform and names (upstream drops only their names, LD-C3);
* a Python list of sample times for a single trajectory is accepted as an array of times
  (upstream raises ValueError; DAT-03); string or boolean `t` is rejected as upstream;
* `max_iter <= 0` is rejected with ValueError also when assigned after construction (upstream
  validates it only in the constructor, OPT-02 / OP-B-7, and an assigned `max_iter = 0` then
  only warns about non-convergence);
* SmoothedFiniteDifference refuses an irregular `t` (its smoother assumes uniform sampling;
  upstream smooths as if uniform, DIF-04);
* WrappedOptimizer(Lasso) with sample weights scales rows by sqrt(w) and normalizes by N as
  upstream; a scalar `sample_weight` is broadcast as upstream;
* parameter attributes reassigned after construction (`opt.threshold = 1`) are used at the
  next fit, as upstream;
* SINDyDerivative(kind="savitzky_golay") refuses a window with fewer than order + 1 samples
  (upstream fits an underdetermined local polynomial; DIF-13);
* differentiation along any axis moves that axis to the front and applies the native time-axis
  method column by column; `axis` is never rewritten (upstream turns a negative `axis` into a
  non-negative one on the first call, so a reused object changes meaning on other ranks);
  `is_uniform` is ignored (uniformity is detected from t; upstream then uses t[1] - t[0]);
* FiniteDifference(periodic=True) needs uniformly spaced samples (the period is n·h, as
  upstream for scalar t) and an even accuracy order (odd orders raise ValueError; upstream
  raises or returns NaN, LD-C1); with drop_endpoints=True `periodic` has no effect, as upstream.
  A periodic FiniteDifference, any SpectralDerivative and a SmoothedFiniteDifference with
  periodic=True are refused as SINDy's time differentiation (NotImplementedError, DIF-08/10:
  the native periodic and spectral derivatives act on spatial grid axes);
* SpectralDerivative treats the axis as periodic and uniform, as upstream, but non-uniform t
  raise ValueError (upstream silently uses t[1] - t[0], CA-5.14); real input only (complex input
  raises NotImplementedError, DIF-10) and the result is float64 (upstream casts back to the
  input dtype, truncating integer input); odd derivatives drop the Nyquist mode (the same as
  upstream's real part);
* PDE data: SINDy differentiates fields along time (axis -2) only; a differentiation method
  with another axis raises NotImplementedError (DAT-09). Controls `u`, `sample_weight`,
  `simulate` (method of lines) and saving are not available for field models (native
  NotImplementedError, docs/pde.md);
* grids (`spatial_grid`, `spatiotemporal_grid`) must be rectilinear with strictly increasing
  coordinates per axis; curvilinear grids raise ValueError (upstream treats them as
  rectilinear, PDE-06). Periodic or spectral spatial derivatives need uniform axes;
* PDELibrary: `differentiation_method` is FiniteDifference (diff_kwargs `order`, `periodic`,
  `is_uniform` (ignored)) or SpectralDerivative (periodic axes); other methods or options raise
  NotImplementedError (PDE-04); implicit_terms / temporal_grid raise NotImplementedError
  (IMP-04). Boundary stencils are the native one-sided stencils of the same accuracy;
* PDELibrary / WeakPDELibrary with a grid cannot be part of a GeneralizedLibrary,
  ConcatLibrary, TensoredLibrary, `+` or `*` (NotImplementedError naming PDE-01: the native
  field path takes one PDE library); a WeakPDELibrary whose grid holds only time (weak ODE)
  raises NotImplementedError (PDE-08); implicit_terms raises (IMP-05);
* names: `get_feature_names` follows upstream (`x0_1`, `x0_11`, `x0x0_1`); equations and
  print use the native product spelling `x0 x0_1`. Fields default to channel names x0, x1, ...
  as upstream (the native default for one channel is u);
* WeakPDELibrary windows are native index boxes, drawn from a native seed that is taken from
  NumPy's global RNG at construction (upstream draws its cells from the global RNG there too);
  `K` is the number of windows; `H_xt` half-widths (physical units, (*space, t) order) become
  2·H/h + 1 grid points per axis (widened with a warning to at least 2p + 1, review M5-R5); `H_xt=None` uses the native default window (about a tenth
  of each axis, at least 2p + 1 points) instead of upstream's L/20 half-widths; windows stay
  inside the grid (they never wrap a periodic boundary). `p` is raised to the derivative
  order as upstream, and must be at least 1 (p = 0 raises ValueError; upstream returns a zero
  target, LD-C10). Quadrature is the composite trapezoid rule on the window grid points
  (upstream uses its own O(h²) weights, LD §4.5) and u^a u_x is integrated exactly in
  conservative form (upstream differentiates u pointwise); other mixed terms follow upstream's
  split. The weak target uses the grid's sample times, as upstream (the `t` given to fit is
  not used for it);
* weak models: `predict` returns the pointwise strong-form derivative field of the same terms
  (grid-shaped), not upstream's weak-feature rows (K, D); `score` is the pointwise field R²
  of that prediction against the time derivative of the field (or `x_dot`), not upstream's R²
  on the weak rows. `WeakPDELibrary.transform` returns the weak rows (K, n_features) as
  upstream;
* `predict` of a field model keeps the input layout (*spatial, time, coord) also for plain
  libraries on gridded data (DAT-10; upstream returns a flattened (n_x·n_t, D) array there).
* the M5c variants are thin mappings onto the native `sindy.ConstrainedSR3`, `sindy.SR3`
  (weights), `sindy.STLSQ(sparse_ind=...)`, `sindy.Ensemble`, `sindy.parameterized` and
  `sindy.reorder_constraints` (docs/guide/variants.md);
* ConstrainedSR3: reg_weight_lam -> lam, relax_coeff_nu -> nu; constraint_order is passed
  explicitly (upstream default "target"); project_output=False, so `coef_` is the sparse
  iterate w as upstream (it satisfies the constraints only approximately; the native default
  projects it). Without constraint_lhs / constraint_rhs it is the native SR3, as upstream.
  Constraints act on the coefficients in physical units also with normalize_columns=True
  (upstream constrains the normalized ones). Inequality constraints (OPT-18) raise
  NotImplementedError naming the PySINDy reference adapter after upstream's parameter checks
  (no constraints or a non-convex regularizer raise ValueError as upstream); verbose_cvxpy and
  constraint_separation_index are accepted and unused. Inconsistent constraints raise
  ValueError and redundant rows warn (native feasibility checks; upstream inverts a singular
  matrix); the constraint matrix is never modified in place (upstream reorders its own
  attribute at every fit with constraint_order="target");
* weighted SR3 / ConstrainedSR3 (OPT-13): an array reg_weight_lam (n_targets, n_features) maps
  to lam=1, weights=reg_weight_lam.T; with a plain regularizer ("l1") an array weight is the
  weighted form ("weighted_l1"), which is upstream's elementwise prox; the attribute keeps the
  array as passed (upstream stores its transpose);
* SR3 / ConstrainedSR3 check their parameters in upstream order, so trimming_fraction outside
  [0, 1] and trimming with unbias raise ValueError as upstream; any other trimming raises
  NotImplementedError (OPT-14);
* STLSQ sparse_ind (OPT-10): the optimizer's `coef_` / `ind_` hold the sparse_ind columns (in
  the given order) and `optvar_non_sparse_` / `ind_non_sparse_` the others (ascending), as
  upstream; `predict`, and the coefficients of a SINDy model, use the full coefficient matrix
  (upstream predicts with the subset only, which mismatches the library width);
* EnsembleOptimizer (ENS-01..03): arguments map one to one except replace -> with_replacement;
  `ensemble_aggregator` receives the list of (n_targets, n_features) models as upstream (the
  native aggregator sees the (n_models, P, D) array). The native seed is drawn from NumPy's
  global RNG at every fit, so np.random.seed makes a fit reproducible, but the resamples
  differ from upstream's draws. `coef_list` holds the models of the last fit only (upstream
  appends across fits). Asking for more rows than exist without replacement, or for
  n_candidates_to_drop >= the number of library columns, raises ValueError (upstream warns and
  ignores the setting when it exceeds the count, and drops every column when it equals it). In SINDy with several trajectories, rows are resampled within each
  trajectory (upstream resamples the stacked rows); `coef_list` is set for the shared mode;
* ParameterizedLibrary (LIB-17): parameters are passed as controls `u` (as upstream); PDE or
  weak libraries inside it raise NotImplementedError (PDE-01: the native field path takes one
  PDE library); the weak-target rescaling `calc_trajectory` is not provided;
* reorder_constraints (UTL-11): the column permutation comes from the native function, so any
  dtype works; the result is 2-D (n_constraints, P*D) as upstream; no deprecation warning;
* WrappedOptimizer with a regressor other than Lasso raises NotImplementedError (OPT-29) also
  when used through SINDy / DiscreteSINDy (it used to fit the native default STLSQ silently);
* an optimizer's `predict` before `fit` raises NotFittedError, as upstream.
Kept for parity although the native API differs: `simulate` with sampled controls interpolates
by cubic spline with extrapolation and drops the last time point with a warning (CTL-05).
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np

import dataclasses as _dc

from .. import differentiation as _d
from .. import ensemble as _ens
from .. import libraries as _l
from .. import optimizers as _o
from .. import pde as _pde
from .. import weak as _weak
from ..model import DiscreteSINDy as _DiscreteSINDy, NotFittedError as _NativeNotFitted
from ..model import SINDy as _SINDy, r2_score
from ..simulate import simulate as _simulate

try:   # optional scikit-learn conformance (Q-04); the native package never imports it
    from sklearn.base import BaseEstimator as _Estimator
    from sklearn.exceptions import ConvergenceWarning as _SkConvergence
    from sklearn.exceptions import NotFittedError as _SkNotFitted
    SKLEARN = True
except ImportError:  # pragma: no cover - exercised in the clean-install gate
    _Estimator, SKLEARN = object, False
    _SkConvergence, _SkNotFitted = UserWarning, ValueError


try:   # sklearn's validation error (ValueError and TypeError); private module, so separate
    from sklearn.utils._param_validation import InvalidParameterError as _SkInvalid
    _INVALID = (_SkInvalid,)
except ImportError:  # pragma: no cover - exercised in the clean-install gate
    _INVALID = (ValueError, TypeError)


class InvalidParameterError(*_INVALID):
    """Invalid estimator argument (WrappedOptimizer around an object without fit / predict);
    a ValueError and TypeError, and sklearn's InvalidParameterError when it is installed."""


class NotFittedError(_NativeNotFitted, *(() if not SKLEARN else (_SkNotFitted,))):
    """Native NotFittedError; also sklearn's when scikit-learn is installed."""


class ConvergenceWarning(_o.ConvergenceWarning, *(() if not SKLEARN else (_SkConvergence,))):
    """Native ConvergenceWarning; also sklearn's when scikit-learn is installed."""


class _Params(_Estimator):
    """Init parameters stored under their own names (sklearn convention). With scikit-learn,
    set_params rebuilds the native object from the updated parameters."""

    def _store(self, values):
        built = {}
        for k, v in values.items():
            if k not in ("self", "kw", "__class__"):
                setattr(self, k, v)
                built[k] = v
        self._built = built

    def _refresh(self):
        """Rebuild the native object if a parameter attribute was reassigned after construction
        (upstream reads attributes at fit time: `opt.threshold = 100; opt.fit(...)`)."""
        built = getattr(self, "_built", None)
        if built and any(getattr(self, k) is not v for k, v in built.items()):
            type(self).__init__(self, **{k: getattr(self, k) for k in built})

    def set_params(self, **params):
        if not SKLEARN:
            raise _nyi("INT-01", "set_params without scikit-learn installed")
        super().set_params(**params)
        self.__init__(**self.get_params(deep=False))
        return self


def _warn_not_converged(name, status):
    if status.state != "converged":
        warnings.warn(f"{name} did not converge after {status.iterations} iterations "
                      f"({status.message})", ConvergenceWarning, stacklevel=3)


class _reemit(warnings.catch_warnings):
    """Run native code and re-emit its ConvergenceWarnings as the compat class (which is also
    sklearn's when available); other warnings pass through unchanged."""

    def __init__(self):
        super().__init__(record=True)

    def __enter__(self):
        self._log = super().__enter__()
        warnings.simplefilter("always")
        return self._log

    def __exit__(self, *exc):
        out = super().__exit__(*exc)
        for r in self._log:
            cat = ConvergenceWarning if issubclass(r.category, _o.ConvergenceWarning) else r.category
            warnings.warn(str(r.message), cat, stacklevel=2)
        return out

__all__ = ["BaseFeatureLibrary", "BaseDifferentiation", "SINDy", "DiscreteSINDy", "PolynomialLibrary", "FourierLibrary", "CustomLibrary",
           "IdentityLibrary", "GeneralizedLibrary", "ConcatLibrary", "TensoredLibrary", "STLSQ",
           "SR3", "WrappedOptimizer", "FiniteDifference", "SmoothedFiniteDifference",
           "SINDyDerivative", "SpectralDerivative", "PDELibrary", "WeakPDELibrary",
           "ConstrainedSR3", "EnsembleOptimizer", "ParameterizedLibrary",
           "reorder_constraints"]


def _nyi(cap, what):
    return NotImplementedError(f"{what} is not available in sindy.compat.pysindy "
                               f"(FEATURE_MATRIX {cap}).")


def _no_verbose(cls, verbose):
    if verbose:
        warnings.warn(f"{cls}(verbose=True): per-iteration printing is not provided; the fitted "
                      "model's status carries the iteration diagnostics (FEATURE_MATRIX OPT-11).")


# Upstream v2.1.0 public names this layer does not provide, with their capability rows.
_UNAVAILABLE = {
    "AxesArray": "UTL-01", "BaseOptimizer": "OPT-01",
    "FROLS": "OPT-24", "MIOSR": "OPT-25",
    "SBR": "OPT-26", "SINDyPI": "IMP-02", "SINDyPILibrary": "IMP-01",
    "SSR": "OPT-23", "StableLinearSR3": "OPT-19", "TrappingSR3": "OPT-20",
}


def __getattr__(name):
    if name in _UNAVAILABLE:
        raise _nyi(_UNAVAILABLE[name], f"pysindy.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _v1(cls, kw, hints):
    bad = [k for k in kw if k in hints]
    if bad:
        raise TypeError(f"{cls}: {bad[0]!r} is a PySINDy v1 argument removed in v2; "
                        f"{hints[bad[0]]}")
    if kw:
        raise TypeError(f"{cls}: unexpected keyword argument(s) {sorted(kw)}")


# ----------------------------------------------------------------------------- libraries
class _Lib(_Params):
    """sklearn-transformer-like wrapper around a native library (INT-06)."""
    native: _l.Library

    def fit(self, x, y=None):
        x = _first(x)
        self.n_features_in_ = np.asarray(x).reshape(len(x), -1).shape[1]
        self.n_output_features_ = self.native.n_terms(self.n_features_in_)
        return self

    def transform(self, x):
        if isinstance(x, (list, tuple)):
            return [self.transform(xi) for xi in x]
        d = getattr(self, "n_features_in_", None)
        if d is None:                                   # upstream requires fit first
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet. "
                                 "Call 'fit' with appropriate arguments before using it.")
        width = np.asarray(x).reshape(len(x), -1).shape[1]
        if width != d:
            raise ValueError(f"x has {width} features, but the library was fitted with {d}")
        return self.native.transform(x)

    @property
    def size(self):
        return self.n_output_features_

    def fit_transform(self, x, y=None):
        return self.fit(x).transform(x)

    def get_feature_names(self, input_features=None):
        d = getattr(self, "n_features_in_", None)
        if input_features is None:
            if d is None:
                raise NotFittedError("library is not fitted; call fit() or pass input_features")
            input_features = [f"x{i}" for i in range(d)]
        return self.native.names(list(input_features))

    def __add__(self, other):
        return ConcatLibrary([self, other])

    def __mul__(self, other):
        if isinstance(self, TensoredLibrary):
            return TensoredLibrary(list(self.libraries) + [other])
        return TensoredLibrary([self, other])

    def __rmul__(self, other):
        return TensoredLibrary([self, other])


def _first(x):
    return x[0] if isinstance(x, (list, tuple)) else x


class BaseFeatureLibrary(_Params):
    """Abstract base, as upstream (LIB-01): its methods raise NotImplementedError. Native
    libraries need no base class (any object with terms/names/transform works, C4)."""

    def fit(self, x, y=None):
        raise NotImplementedError

    def transform(self, x):
        raise NotImplementedError

    def get_feature_names(self, input_features=None):
        raise NotImplementedError


class PolynomialLibrary(_Lib):
    def __init__(self, degree=2, include_interaction=True, interaction_only=False,
                 include_bias=True, order="C", **kw):
        _v1("PolynomialLibrary", kw, {})
        self._store(locals())
        if order != "C":
            raise _nyi("LIB-09", "order='F'")
        self.degree, self.include_bias = degree, include_bias
        self.native = _l.Polynomial(degree, include_bias, interaction_only, include_interaction)

    @property
    def powers_(self):
        return self.native.exponents(self.n_features_in_)


def IdentityLibrary():  # noqa: N802 - upstream spelling (LIB-13: a factory, as upstream)
    return PolynomialLibrary(degree=1, include_bias=False)


class FourierLibrary(_Lib):
    def __init__(self, n_frequencies=1, include_sin=True, include_cos=True, **kw):
        _v1("FourierLibrary", kw, {})
        self._store(locals())
        self.native = _l.Fourier(n_frequencies, include_sin, include_cos)


class CustomLibrary(_Lib):
    def __init__(self, library_functions, function_names=None, interaction_only=True,
                 include_bias=False, **kw):
        _v1("CustomLibrary", kw, {})
        self._store(locals())
        self.native = _l.Custom(library_functions, function_names, interaction_only, include_bias)


class ConcatLibrary(_Lib):
    def __init__(self, libraries: Sequence):
        self.libraries = libraries
        if not isinstance(libraries, list):
            self.libraries = list(libraries)
        if not self.libraries:
            raise ValueError("Empty or nil value were passed as libraries")
        self.native = _l.Concat(tuple(_native_lib(lib) for lib in self.libraries))


def _unique(seq):
    return list(dict.fromkeys(int(i) for i in seq))


def _on(lib, inputs):
    native = _native_lib(lib)
    return native if inputs is None else native.on(_unique(inputs))


class TensoredLibrary(_Lib):
    """Row-wise products of the libraries' features (LIB-04); `inputs_per_library[i]` selects
    the input columns of library i (duplicates removed, order kept, as upstream)."""

    def __init__(self, libraries, inputs_per_library=None):
        self.libraries, self.inputs_per_library = libraries, inputs_per_library
        libs = list(libraries)
        if len(libs) < 2:
            raise ValueError("TensoredLibrary needs at least two libraries")
        if inputs_per_library is not None and len(inputs_per_library) != len(libs):
            raise ValueError("inputs_per_library needs one entry per library")
        ins = inputs_per_library if inputs_per_library is not None else [None] * len(libs)
        self.native = _l.Tensor(tuple(_on(lib, i) for lib, i in zip(libs, ins)))

    def _set_inputs_per_library(self, inputs_per_library):
        self.__init__(self.libraries, inputs_per_library)


class GeneralizedLibrary(_Lib):
    """Concatenation of libraries on input subsets plus selected tensor products (LIB-05),
    built from native `+`, `*` and `on`. Validation messages follow upstream."""

    def __init__(self, libraries, tensor_array=None, inputs_per_library=None,
                 exclude_libraries=()):
        self._store(locals())
        libraries = list(libraries)
        if not libraries:
            raise ValueError("Empty or nonsensical library list passed to this library.")
        if inputs_per_library is not None:
            if len(inputs_per_library) != len(libraries):
                raise ValueError("If specifying different inputs for each library, then first "
                                 "dimension of inputs_per_library must be equal to the number "
                                 "of libraries being used.")
            if isinstance(inputs_per_library, np.ndarray):
                warnings.warn("inputs_per_library should no longer be passed as a numpy array",
                              UserWarning)
                inputs_per_library = [list(row) for row in inputs_per_library]
            if any(i < 0 for inputs in inputs_per_library for i in inputs):
                raise ValueError("The inputs_per_library parameter must be a numpy array of "
                                 "integers with values between 0 and len(input_variables) - 1.")
        if tensor_array is not None:
            ta = np.asarray(tensor_array)
            if ta.ndim != 2:
                raise ValueError("Tensor product array should be 2D list.")
            if ta.shape[-1] != len(libraries):
                raise ValueError("If specifying tensor products between libraries, then last "
                                 "dimension of tensor_array must be equal to the number of "
                                 "libraries being used.")
            if np.any(ta > 1) or np.any(ta < 0):
                raise ValueError("The tensor_array parameter must be a numpy array of booleans, "
                                 "so values must be either 0 or 1.")
            if np.any(ta.sum(axis=1) < 2):
                raise ValueError("If specifying libraries to tensor together, must specify at "
                                 "least two libraries (there should be at least two entries "
                                 "with value 1 in the tensor_array).")
        ins = inputs_per_library if inputs_per_library is not None else [None] * len(libraries)
        parts = [_on(lib, i) for lib, i in zip(libraries, ins)]
        for row in ([] if tensor_array is None else np.asarray(tensor_array)):
            parts.append(_l.Tensor(tuple(parts[j] for j in np.flatnonzero(row))))
        keep = [p for k, p in enumerate(parts) if k not in list(exclude_libraries)]
        if not keep:
            raise ValueError("exclude_libraries removes every library")
        self.native = keep[0] if len(keep) == 1 else _l.Concat(tuple(keep))


class ParameterizedLibrary(_Lib):
    """SINDy-CP parameterized library (LIB-17) on the native `sindy.parameterized`: parameter
    terms (on the last num_parameters inputs, passed as controls u) times feature terms (on the
    first num_features inputs), with upstream's term set, order and names."""

    def __init__(self, parameter_library=PolynomialLibrary(degree=1),
                 feature_library=PolynomialLibrary(), num_parameters=3, num_features=3):
        self._store(locals())
        if num_parameters <= 0 or num_features <= 0:
            raise ValueError("Both num_parameter and num_feature must be positive.")
        for name, lib in (("parameter_library", parameter_library),
                          ("feature_library", feature_library)):
            if lib is None:
                raise ValueError(f"{name} must be a feature library, got None")
        self.native = _l.parameterized(_native_lib(feature_library),
                                       _native_lib(parameter_library), num_features,
                                       num_parameters)


def _native_lib(lib):
    if _field_lib(lib) or isinstance(lib, WeakPDELibrary):
        raise _nyi("PDE-01", f"{type(lib).__name__} with a grid where a pointwise library is "
                   "needed (inside GeneralizedLibrary, ConcatLibrary, TensoredLibrary, +, *, or "
                   "in DiscreteSINDy): the native field path takes a single PDE library")
    if isinstance(lib, _Lib):
        return lib.native
    if isinstance(lib, _l.Library):
        return lib
    raise _nyi("MOD-11", f"library of type {type(lib).__name__}")


# ----------------------------------------------------------------------------- optimizers
class _Opt(_Params):
    native = None

    def _fit_native(self):
        """The native optimizer used for the next fit (EnsembleOptimizer draws its seed here)."""
        self._refresh()
        if self.native is None:
            raise _nyi("OPT-29", f"WrappedOptimizer({type(self.optimizer).__name__})")
        return self.native

    def fit(self, x, y, sample_weight=None):
        native = self._fit_native()
        y = np.asarray(y, dtype=np.float64)
        y2 = y[:, None] if y.ndim == 1 else y
        if sample_weight is not None:            # upstream broadcasts a scalar weight
            sample_weight = np.broadcast_to(np.asarray(sample_weight, dtype=np.float64),
                                            (np.shape(x)[0],))
        if sample_weight is not None and isinstance(self, WrappedOptimizer):
            # upstream rescales rows by sqrt(w) and fits the wrapped regressor unweighted, so
            # the Lasso objective is normalized by N, not by sum(w) (review M4 m-2)
            r = np.sqrt(sample_weight)[:, None]
            res = native.fit(np.asarray(x, dtype=np.float64) * r, y2 * r)
        else:
            res = native.fit(x, y2, sample_weight=sample_weight)
        _warn_not_converged(type(self).__name__, res.status)
        self._set_fit(res.coef, res.support, res.status, getattr(res, "coef_list", None))
        return self

    def _set_fit(self, coef, support, status, coef_list=None):
        """Upstream fitted attributes from native Ξ (P, D) and support (P, D)."""
        self._coef_full = coef.T.copy()
        self.coef_ = coef.T.copy()              # upstream convention (n_targets, n_features)
        self.ind_ = support.T.copy()
        self.status_ = status
        self.iters = status.iterations
        self.intercept_ = 0.0

    def predict(self, x):
        if not hasattr(self, "_coef_full"):
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet.")
        return np.asarray(x, dtype=np.float64) @ self._coef_full.T

    @property
    def complexity(self):
        if not hasattr(self, "ind_"):
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet.")
        return int(np.count_nonzero(self.ind_))


class STLSQ(_Opt):
    def fit(self, x, y, sample_weight=None):
        super().fit(x, y, sample_weight=sample_weight)
        if not np.all(np.any(self.ind_, axis=1)):        # upstream warns per eliminated target
            warnings.warn(f"Sparsity parameter is too big ({self.threshold}) and eliminated all "
                          "coefficients")
        return self

    def __init__(self, threshold=0.1, alpha=0.05, max_iter=20, ridge_kw=None,
                 normalize_columns=False, copy_X=True, initial_guess=None, verbose=False,
                 sparse_ind=None, unbias=True, **kw):
        _v1("STLSQ", kw, {})
        self._store(locals())
        _no_verbose("STLSQ", verbose)
        if ridge_kw:
            raise _nyi("OPT-09", "ridge_kw")
        if threshold < 0:
            raise ValueError("threshold cannot be negative")
        if alpha < 0:
            raise ValueError("alpha cannot be negative")
        self.threshold, self.alpha = threshold, alpha
        g = None if initial_guess is None else np.atleast_2d(initial_guess).T
        self.native = _o.STLSQ(threshold, alpha, max_iter, normalize_columns, unbias, g,
                               sparse_ind=None if sparse_ind is None else
                               tuple(int(i) for i in np.atleast_1d(sparse_ind)))

    def _set_fit(self, coef, support, status, coef_list=None):
        """sparse_ind (OPT-10): as upstream, coef_ / ind_ hold the sparse_ind columns (in the
        given order) and optvar_non_sparse_ / ind_non_sparse_ the others (ascending)."""
        super()._set_fit(coef, support, status)
        if self.sparse_ind is None:
            return
        s = list(self.native.sparse_ind)
        rest = [i for i in range(coef.shape[0]) if i not in s]
        self.coef_, self.ind_ = coef[s].T.copy(), support[s].T.copy()
        self.optvar_non_sparse_ = coef[rest].T.copy()
        self.ind_non_sparse_ = support[rest].T.copy()


_REGULARIZERS = ("l0", "l1", "l2", "weighted_l0", "weighted_l1", "weighted_l2")


def _sr3_args(cls, reg_weight_lam, regularizer, relax_coeff_nu, tol, trimming_fraction,
              unbias, initial_guess):
    """Upstream SR3 parameter checks (in upstream order) and the native lam / regularizer /
    weights. An array reg_weight_lam (n_targets, n_features) is the weighted form (OPT-13):
    lam = 1, weights = reg_weight_lam.T, with the plain regularizer names mapped to their
    weighted_ forms (upstream's prox treats an array weight elementwise either way)."""
    if relax_coeff_nu <= 0:
        raise ValueError("relax_coeff_nu must be positive")
    if tol <= 0:
        raise ValueError("tol must be positive")
    if trimming_fraction < 0 or trimming_fraction > 1:
        raise ValueError("trimming fraction must be between 0 and 1")
    if trimming_fraction > 0 and unbias:
        raise ValueError("Unbiasing counteracts some of the effects of trimming.  Either set "
                         "unbias=False or trimming_fraction=0.0")
    if regularizer.lower() not in _REGULARIZERS:
        raise NotImplementedError("Please use a valid thresholder, l0, l1, l2, "
                                  "weighted_l0, weighted_l1, weighted_l2.")
    weighted = regularizer.lower().startswith("weighted_")
    if weighted and not isinstance(reg_weight_lam, np.ndarray):
        raise ValueError("weighted regularization requires the reg_weight_lam parameter to be "
                         "a 2d array")
    if np.any(np.asarray(reg_weight_lam) < 0):
        raise ValueError("reg_weight_lam cannot contain negative entries")
    if trimming_fraction:
        raise _nyi("OPT-14", f"{cls} trimming")
    g = None if initial_guess is None else np.atleast_2d(initial_guess).T
    reg = regularizer.lower()
    if isinstance(reg_weight_lam, np.ndarray) and reg_weight_lam.ndim:
        w = np.asarray(reg_weight_lam, dtype=np.float64)
        if w.ndim != 2:
            raise ValueError("reg_weight_lam must be a 2-D array (n_targets, n_features) for "
                             f"weighted regularization, got shape {w.shape}")
        return dict(lam=1.0, regularizer=reg if weighted else "weighted_" + reg,
                    weights=w.T, initial_guess=g)
    return dict(lam=float(reg_weight_lam), regularizer=reg[len("weighted_"):] if weighted
                else reg, initial_guess=g)


class SR3(_Opt):
    def __init__(self, reg_weight_lam=0.005, regularizer="L0", relax_coeff_nu=1.0, tol=1e-5,
                 trimming_fraction=0.0, trimming_step_size=1.0, max_iter=30, copy_X=True,
                 initial_guess=None, normalize_columns=False, verbose=False, unbias=False, **kw):
        _v1("SR3", kw, {"threshold": "use reg_weight_lam = threshold**2 / (2 * relax_coeff_nu) "
                        "for L0 (SR3.calculate_l0_weight)", "nu": "renamed relax_coeff_nu",
                        "thresholder": "renamed regularizer"})
        self._store(locals())
        _no_verbose("SR3", verbose)
        a = _sr3_args("SR3", reg_weight_lam, regularizer, relax_coeff_nu, tol, trimming_fraction,
                      unbias, initial_guess)
        self.native = _o.SR3(nu=relax_coeff_nu, tol=tol, max_iter=max_iter,
                             normalize_columns=normalize_columns, unbias=unbias, **a)

    @staticmethod
    def calculate_l0_weight(threshold, relax_coeff_nu):
        return _o.SR3.l0_weight(threshold, relax_coeff_nu)


class ConstrainedSR3(SR3):
    """Equality-constrained SR3 (OPT-17) on the native `sindy.ConstrainedSR3`: reg_weight_lam
    -> lam, relax_coeff_nu -> nu, constraint_order passed explicitly (upstream default
    "target"), project_output=False (upstream returns the sparse iterate). Without constraints
    it is the native SR3, as upstream. Inequality constraints (OPT-18) raise
    NotImplementedError naming the PySINDy reference adapter."""

    def __init__(self, reg_weight_lam=0.005, regularizer="l0", relax_coeff_nu=1.0, tol=1e-5,
                 max_iter=30, trimming_fraction=0.0, trimming_step_size=1.0,
                 constraint_lhs=None, constraint_rhs=None, constraint_order="target",
                 normalize_columns=False, copy_X=True, initial_guess=None,
                 equality_constraints=False, inequality_constraints=False,
                 constraint_separation_index=None, verbose=False, verbose_cvxpy=False,
                 unbias=False):
        self._store(locals())
        _no_verbose("ConstrainedSR3", verbose)
        a = _sr3_args("ConstrainedSR3", reg_weight_lam, regularizer, relax_coeff_nu, tol,
                      trimming_fraction, unbias, initial_guess)
        use = constraint_lhs is not None or constraint_rhs is not None
        if use and not equality_constraints and not inequality_constraints:
            warnings.warn("constraint_lhs and constraint_rhs passed to the optimizer,  but user "
                          "did not specify if the constraints were equality or inequality "
                          "constraints. Assuming equality constraints.")
        if use:
            if constraint_order not in ("feature", "target"):
                raise ValueError("constraint_order must be either 'feature' or 'target'")
            if unbias:
                raise ValueError("Constraints are incompatible with an unbiasing step.  Set "
                                 "unbias=False")
        if inequality_constraints:
            if not use:
                raise ValueError("Use of inequality constraints requires constraint_lhs and "
                                 "constraint_rhs.")
            if regularizer.lower() not in ("l1", "l2", "weighted_l1", "weighted_l2"):
                raise ValueError("Use of inequality constraints requires a convex regularizer.")
        common = dict(nu=relax_coeff_nu, tol=tol, max_iter=max_iter,
                      normalize_columns=normalize_columns, unbias=unbias, **a)
        if not use:
            self.native = _o.SR3(**common)
            return
        if constraint_lhs is None or constraint_rhs is None:
            raise ValueError("ConstrainedSR3 needs both constraint_lhs and constraint_rhs")
        self.native = _o.ConstrainedSR3(constraint_lhs=constraint_lhs,
                                        constraint_rhs=constraint_rhs,
                                        constraint_order=constraint_order, project_output=False,
                                        inequality_constraints=bool(inequality_constraints),
                                        **common)


class EnsembleOptimizer(_Opt):
    """Bagging / library ensembles (ENS-01..03) on the native `sindy.Ensemble`. Arguments map
    one to one (replace -> with_replacement); `ensemble_aggregator(list of (n_targets,
    n_features) arrays)` is wrapped for the native (n_models, P, D) array; `coef_list` is the
    list of every model's (n_targets, n_features) coefficients of the last fit. The native
    seed is drawn from NumPy's global RNG at each fit, so np.random.seed reproduces a fit as
    upstream (the draws themselves differ from upstream's)."""

    def __init__(self, opt, bagging=False, library_ensemble=False, n_models=20, n_subset=None,
                 n_candidates_to_drop=1, replace=True, ensemble_aggregator=None):
        self._store(locals())
        if not bagging and not library_ensemble:
            raise ValueError("If not ensembling data or library terms, use another optimizer")
        if bagging and n_subset is not None and n_subset < 1:
            raise ValueError("n_subset must be a positive integer or None if bagging")
        if library_ensemble and (n_candidates_to_drop is None or n_candidates_to_drop < 1):
            raise ValueError("n_candidates_to_drop must be a positive integer if ensembling "
                             "library")
        if n_models < 1:
            raise ValueError("n_models must be a positive integer")
        self.coef_list = []
        agg = "median" if ensemble_aggregator is None else \
            (lambda c, f=ensemble_aggregator: np.asarray(f([ci.T for ci in c])).T)
        self._base = _native_opt(opt)
        self.native = _ens.Ensemble(self._base._fit_native(), bagging=bagging,
                                    library_ensemble=library_ensemble, n_models=n_models,
                                    n_subset=n_subset, with_replacement=replace,
                                    n_candidates_to_drop=n_candidates_to_drop, aggregator=agg,
                                    seed=0)

    def _fit_native(self):
        native = super()._fit_native()
        return _dc.replace(native, seed=int(np.random.randint(0, 2**31 - 1)))

    def _set_fit(self, coef, support, status, coef_list=None):
        super()._set_fit(coef, support, status)
        if coef_list is not None:
            self.coef_list = [c.T.copy() for c in coef_list]


class WrappedOptimizer(_Opt):
    """Fits the wrapped regressor once per target, as PySINDy (MultiOutputRegressor), OPT-27..29:
    * scikit-learn `Lasso(fit_intercept=False)` maps onto the native Lasso (its parameters are
      read by name; scikit-learn itself is never imported for this);
    * a compat optimizer of this module (STLSQ, SR3, ConstrainedSR3 without constraints,
      EnsembleOptimizer) is unwrapped to its native configuration;
    * any other object with callable `fit` and `predict` is copied per target (sklearn clone
      when available, else deepcopy), fitted on (Θ, y_i), and read through `coef_`; its
      intercept is ignored (the library owns the bias, as upstream).
    Around the last two, normalize_columns and unbias act as in PySINDy's BaseOptimizer
    (support |coef| > 1e-14, unbias = least squares on the support). An object without a
    callable fit or predict raises InvalidParameterError at fit time (upstream validates in
    MultiOutputRegressor.fit); one without coef_ raises AttributeError. A raw regressor (not
    wrapped) passed to SINDy is fitted once on (Θ, Y) and read through coef_, as upstream.
    Known convention difference (M6 review M6-R12, docs/EXCLUSIONS.md):
    * Coefficients match PySINDy 2.1.0 to ≤ 5e-12.
    * Predictions here are Θ·coef with the final (unbiased, de-normalized) coefficients.
    * Upstream WrappedOptimizer.predict calls the inner regressor instead: before unbiasing,
      with its intercept, in normalized coordinates. Upstream predictions can therefore differ
      from its own coefficients (e.g. SR3 0.29, ElasticNet 7.6, and normalized Ridge at the
      scale of the data).
    * This is an upstream defect (research/upstream/bugs BUG-0083), not emulated."""

    def __init__(self, optimizer, normalize_columns=False, unbias=True):
        self._store(locals())
        if type(optimizer).__name__ != "Lasso" or isinstance(optimizer, _Opt):
            self.native = WrappedPerTarget(optimizer, bool(normalize_columns), bool(unbias))
            return
        p = optimizer.get_params()
        if p.get("fit_intercept", True):
            raise ValueError("use Lasso(fit_intercept=False): the intercept belongs to the library")
        if p.get("positive") or p.get("selection", "cyclic") != "cyclic":
            raise _nyi("OPT-29", "Lasso(positive=True) or random selection")
        self.native = _o.Lasso(p["alpha"], p["max_iter"], p["tol"], normalize_columns, unbias)

    def _fit_native(self):
        native = super()._fit_native()
        if isinstance(native, WrappedPerTarget):
            native.validate()
        return native


class WrappedPerTarget:
    """Native optimizer protocol (fit -> Result, params) for WrappedOptimizer around a compat
    optimizer or a generic fit / coef_ regressor; see WrappedOptimizer."""

    joint = False      # raw regressor passed to SINDy: one fit on (Θ, Y), as upstream 2.1.0

    def __init__(self, est, normalize_columns, unbias):
        self.est, self.normalize_columns, self.unbias = est, normalize_columns, unbias

    def validate(self):
        if isinstance(self.est, _Opt):
            return
        for m in ("fit", "predict"):
            if not callable(getattr(self.est, m, None)):
                raise InvalidParameterError(
                    f"The 'estimator' parameter of MultiOutputRegressor must be an object "
                    f"implementing 'fit' and 'predict'. Got {self.est!r} instead.")

    def _copy(self):
        if SKLEARN and hasattr(self.est, "get_params"):
            from sklearn.base import clone
            return clone(self.est)
        import copy
        return copy.deepcopy(self.est)

    def fit(self, theta, y, sample_weight=None):
        self.validate()
        theta, y, _ = _o._check_inputs(theta, y, sample_weight)    # rows scaled by sqrt(w)
        xs, norms = _o._normalize(theta, self.normalize_columns)
        n, p = xs.shape
        cols, notes, iters = [], [], [0]
        if self.joint:
            e = self._copy()
            e.fit(xs, y)
            cols = list(np.reshape(np.asarray(e.coef_, dtype=np.float64), (-1, p)))
        for i in range(0 if self.joint else y.shape[1]):
            if isinstance(self.est, _Opt):
                res = self.est._fit_native().fit(xs, y[:, [i]])
                cols.append(res.coef[:, 0])
                notes.append(res.status.state)
                iters.append(res.status.iterations)
            else:
                e = self._copy()
                e.fit(xs, y[:, i])
                cols.append(np.reshape(np.asarray(e.coef_, dtype=np.float64), (-1, p))[0])
        coef = np.stack(cols, axis=1)
        support = np.abs(coef) > 1e-14
        if self.unbias and support.any():
            coef = _o._unbias(xs, y, support)[0]
        if norms is not None:
            coef = coef / norms[:, None]
        state = next((s for s in notes if s != "converged"), "converged")
        name = type(self.est).__name__
        return _o.Result(coef, support, _o.SolverStatus(
            state, max(iters), f"WrappedOptimizer({name}) fitted per target"
            + (f" (inner states {notes})" if notes else ""),
            column_scale=None if norms is None else tuple(map(float, norms))))

    def params(self):
        return {"type": "compat_wrapped", "estimator": type(self.est).__name__,
                "normalize_columns": self.normalize_columns, "unbias": self.unbias}


def reorder_constraints(arr, n_features, output_order="feature"):
    """Switch between 'feature' and 'target' constraint order (UTL-11), as upstream: the
    column permutation is the native `sindy.reorder_constraints` of the column indices, so any
    dtype works; the result is 2-D (n_constraints, -1). No deprecation warning."""
    arr = np.asarray(arr)
    n_constraints = arr.shape[0] if arr.ndim > 1 else 1
    flat = arr.reshape((n_constraints, -1))
    perm = _o.reorder_constraints(np.arange(flat.shape[1], dtype=np.float64)[None, :],
                                  n_features, output_order)[0].astype(int)
    return flat[:, perm]


def _native_opt(opt):
    if opt is None:
        return STLSQ()
    if isinstance(opt, _Opt):
        return opt
    if type(opt).__name__ == "Lasso":         # raw sklearn Lasso: upstream fits it as-is, no unbias
        return WrappedOptimizer(opt, unbias=False)
    if callable(getattr(opt, "fit", None)) and callable(getattr(opt, "predict", None)):
        w = WrappedOptimizer(opt, unbias=False)  # other raw regressors: one joint fit, as upstream
        w.native.joint = True
        return w
    raise _nyi("MOD-11", f"optimizer of type {type(opt).__name__}")


# ----------------------------------------------------------------------------- differentiation
def _dt_of(t, n):
    """Scalar step, or the validated sample times (uniform or not; DAT-03, DIF-04)."""
    if t is None:
        raise ValueError("t is required for every trajectory (got None)")
    if np.ndim(t) == 0:
        if isinstance(t, (str, bytes, bool, np.bool_)) or not np.isreal(t):
            raise ValueError(f"t must be a positive real scalar or an array of times, got {t!r}")
        return float(t)
    from .._validate import sample_times
    h, tt = sample_times(n, t=t)
    return h if h is not None else tt


class BaseDifferentiation(_Params):
    """Abstract base, as upstream (DIF-01): `_differentiate` raises NotImplementedError."""

    def _differentiate(self, x, t=1):
        raise NotImplementedError

    def __call__(self, x, t=1):
        return self._differentiate(x, t)


def _axis_of(axis, ndim):
    """Upstream axis convention: any array axis, negative counted from the end (DAT-09)."""
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)) or \
            not -ndim <= axis < max(ndim, 1):
        raise ValueError(f"axis {axis!r} is out of range for an array with {ndim} axes")
    return int(axis) % max(ndim, 1)


def _along(x, axis, t, fn):
    """Apply a native time-axis method fn((n, m) array, step or times) -> (x_dot, x_used) along
    array axis `axis` of x (moved to the front and flattened; no numerics here)."""
    x = np.asarray(x, dtype=np.float64)
    ax = _axis_of(axis, x.ndim)
    xm = np.moveaxis(x, ax, 0)
    xd, used = fn(xm.reshape(xm.shape[0], -1), _dt_of(t, xm.shape[0]))
    return (np.moveaxis(np.asarray(xd).reshape(xm.shape), 0, ax),
            np.moveaxis(np.asarray(used).reshape(xm.shape), 0, ax))


def _periodic_axis(t, n):
    """A one-axis periodic native Grid for a uniformly sampled axis of n points: from a scalar
    step, or from sample times (non-uniform times raise ValueError, DIF-08/DIF-10)."""
    if np.ndim(t) == 0:
        h = _dt_of(t, n)
        return _pde.Grid.uniform(n, h, periodic=True)
    c = np.asarray(t, dtype=np.float64)
    if c.shape != (n,):
        raise ValueError(f"t has {c.size} entries for an axis of {n} points")
    return _pde.Grid(c, periodic=True)


class FiniteDifference(_Params):
    """Finite differences along any array axis (default 0, as upstream; SINDy uses -2, the time
    axis of PySINDy's (*spatial, time, coord) layout). `periodic=True` wraps centred stencils
    around a uniformly sampled axis (native periodic stencils, DIF-08)."""

    def __init__(self, order=2, d=1, axis=0, is_uniform=False, drop_endpoints=False,
                 periodic=False):
        self._store(locals())
        if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
            raise ValueError(f"axis must be an integer, got {axis!r}")
        self.order, self.d, self.axis = order, d, axis
        self.periodic, self.drop_endpoints = periodic, drop_endpoints
        self.native = _d.FiniteDifference(order, d, "drop" if drop_endpoints else "one_sided")

    def _pair(self, x, t):
        """(x_dot, smoothed x) along self.axis."""
        if getattr(self, "periodic", False) and not getattr(self, "drop_endpoints", False):
            # upstream: periodic has no effect with drop_endpoints=True (NaN endpoints)
            x = np.asarray(x, dtype=np.float64)
            ax = _axis_of(self.axis, x.ndim)
            grid = _periodic_axis(t, x.shape[ax])
            xd = _pde.derivative_along(x, grid, 0, self.d, "finite_difference", self.order,
                                       array_axis=ax)
            return xd, x
        return _along(x, self.axis, t, self.native.apply)

    def __call__(self, x, t=1):
        x_dot, self.smoothed_x_ = self._pair(x, t)
        return x_dot

    _differentiate = __call__                     # upstream's private hook, used by its examples

    def _time_native(self, what="SINDy"):
        """The native time-axis method used by SINDy.fit / score (time = axis -2)."""
        if getattr(self, "periodic", False):
            raise _nyi("DIF-08", f"periodic {type(self).__name__} as the time differentiation "
                       f"of {what} (native periodic stencils act on spatial grid axes)")
        return self.native

    def _apply(self, x, t):
        return self._time_native("score").apply(x, _dt_of(t, np.asarray(x).shape[0]))


class SmoothedFiniteDifference(FiniteDifference):
    def __init__(self, smoother=None, smoother_kws=None, save_smooth=True, **fd_kws):
        super().__init__(**fd_kws)
        if self.periodic:
            raise _nyi("DIF-08", "SmoothedFiniteDifference(periodic=True)")
        self.smoother, self.smoother_kws, self.save_smooth = smoother, smoother_kws, save_smooth
        kws = dict(smoother_kws or {})
        if smoother is not None and getattr(smoother, "__name__", "") != "savgol_filter":
            fn = smoother
            native_smoother = lambda x: fn(x, **kws)  # noqa: E731
            self.native = _d.SmoothedFiniteDifference(self.order, self.d, self.native.boundary,
                                                      regress_on_smoothed=save_smooth,
                                                      smoother=native_smoother)
        else:
            kws.pop("axis", None)        # smoothing follows self.axis (the axis moved to front)
            self.native = _d.SmoothedFiniteDifference(
                self.order, self.d, self.native.boundary, kws.pop("window_length", 11),
                kws.pop("polyorder", 3), save_smooth)
            if kws:
                raise _nyi("DIF-09", f"savgol_filter options {sorted(kws)}")


class SINDyDerivative(FiniteDifference):
    """`derivative`-package methods (DIF-11). Native: kind="savitzky_golay" (DIF-13), which does
    not smooth the state (the `derivative` package returns x unchanged), so save_smooth has no
    effect. Other kinds raise NotImplementedError naming their capability."""
    _KINDS = {"spline": "DIF-14", "trend_filtered": "DIF-15", "kalman": "DIF-16",
              "finite_difference": "DIF-11", "spectral": "DIF-10"}

    def __init__(self, axis=0, save_smooth=True, **kwargs):
        self.axis, self.save_smooth, self.kwargs = axis, save_smooth, dict(kwargs)
        kind = self.kwargs.get("kind")
        if kind != "savitzky_golay":
            # constructed lazily like upstream (its tests build instances at import time);
            # any use raises, naming the capability
            self.native = _Refuse(self._KINDS.get(kind, "DIF-11"), f"SINDyDerivative(kind={kind!r})")
            return
        extra = set(self.kwargs) - {"kind", "left", "right", "order", "iwindow"}
        if extra:
            raise _nyi("DIF-13", f"savitzky_golay options {sorted(extra)}")
        self.native = _d.SavitzkyGolay(self.kwargs["left"], self.kwargs["right"],
                                       self.kwargs["order"], self.kwargs.get("iwindow", False))


class SpectralDerivative(_Params):
    """FFT derivative along one array axis (DIF-10), mapped onto the native spectral derivative
    of a one-axis periodic grid built from `t` (scalar step, or uniform sample times; upstream
    uses t[1] - t[0] even for irregular t, here non-uniform t raise ValueError). As upstream,
    the axis is treated as periodic and x is not smoothed (smoothed_x_ is x)."""

    def __init__(self, d=1, axis=0):
        self._store(locals())
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 1:
            raise ValueError("differentiation order must be a positive int")
        self.d, self.axis = d, axis

    def _differentiate(self, x, t=1):
        if np.iscomplexobj(x):
            raise _nyi("DIF-10", "SpectralDerivative of complex data")
        x = np.asarray(x, dtype=np.float64)
        ax = _axis_of(self.axis, x.ndim)
        grid = _periodic_axis(t, x.shape[ax])
        self.smoothed_x_ = x
        return _pde.derivative_along(x, grid, 0, self.d, "spectral", array_axis=ax)

    __call__ = _differentiate

    def _time_native(self, what="SINDy"):
        raise _nyi("DIF-10", f"SpectralDerivative as the time differentiation of {what} "
                   "(the native spectral derivative acts on periodic spatial grid axes)")



class _Refuse:
    """Stands in for a native object that is not available; every use raises (C7)."""

    def __init__(self, cap, what):
        self._err = (cap, what)

    def __getattr__(self, name):
        raise _nyi(*self._err)

    def __call__(self, *a, **k):
        raise _nyi(*self._err)


def _native_diff(d):
    if d is None:
        return FiniteDifference(axis=-2)
    if isinstance(d, (FiniteDifference, SpectralDerivative)):
        return d             # refusals (periodic / spectral time derivative) are raised at fit
    raise _nyi("DIF-11", f"differentiation method of type {type(d).__name__}")


# ----------------------------------------------------------------------------- PDE libraries
def _axis_names(n):
    """Native grid axis names that reproduce upstream derivative names (x0_1, x0_12, ...)."""
    return tuple(str(k + 1) for k in range(n))


def _rectilinear(g, n_axes, what):
    """Per-axis 1-D coordinates of a PySINDy grid array (*axes, n_axes); curvilinear grids
    (coordinates varying across other axes) raise ValueError (PDE-06)."""
    if g.ndim != n_axes + 1 or g.shape[-1] != n_axes:
        raise ValueError(f"{what} must have shape (*axes, {n_axes}) with one coordinate per "
                         f"axis, got {g.shape}")
    coords = []
    for k in range(n_axes):
        idx = tuple(slice(None) if j == k else 0 for j in range(n_axes)) + (k,)
        c = np.asarray(g[idx], dtype=np.float64)
        shape = [1] * n_axes
        shape[k] = c.size
        if not np.array_equal(np.broadcast_to(c.reshape(shape), g.shape[:-1]), g[..., k]):
            raise ValueError(f"{what}: axis {k} coordinates vary along other axes; only "
                             "rectilinear grids are supported (FEATURE_MATRIX PDE-06)")
        coords.append(c)
    return coords


def _spatial_method(differentiation_method, diff_kwargs, cls):
    """(native method, accuracy order, periodic) for upstream's spatial differentiation class
    and its keyword arguments (PDE-04)."""
    kw = dict(diff_kwargs or {})
    kw.pop("is_uniform", None)                 # uniformity comes from the grid itself
    if differentiation_method is SpectralDerivative:
        if kw:
            raise _nyi("PDE-04", f"{cls}(differentiation_method=SpectralDerivative, "
                       f"diff_kwargs={sorted(kw)})")
        return "spectral", 2, True
    if differentiation_method is FiniteDifference:
        order, periodic = kw.pop("order", 2), bool(kw.pop("periodic", False))
        if kw:
            raise _nyi("PDE-04", f"{cls} FiniteDifference diff_kwargs {sorted(kw)}")
        return "finite_difference", order, periodic
    name = getattr(differentiation_method, "__name__", type(differentiation_method).__name__)
    raise _nyi("PDE-04", f"{cls}(differentiation_method={name}); native spatial derivatives "
               "are FiniteDifference and SpectralDerivative")


def _multiindices(n_axes, derivative_order, multiindices):
    if multiindices is not None:
        return [tuple(int(v) for v in np.atleast_1d(a)) for a in multiindices]
    from itertools import product
    return [a for a in product(range(derivative_order + 1), repeat=n_axes)
            if 0 < sum(a) <= derivative_order]


def _to_canonical(x):
    """PySINDy field (*space, time, coord) -> native (time, *space, coord)."""
    return np.moveaxis(np.asarray(x, dtype=np.float64), -2, 0)


def _from_canonical(x):
    return np.moveaxis(x, 0, -2)


class _FieldLib(_Lib):
    """Shared parts of the PDE library wrappers: upstream feature names and fitted state."""
    _grid = None
    _alphas: list = []

    def fit(self, x, y=None):
        x = np.asarray(_first(x))
        d = x.shape[-1] if x.ndim > 1 else 1
        self.n_features_in_ = d
        self.function_library.fit(np.zeros((1, d)))
        self.n_output_features_ = len(self.get_feature_names())
        return self

    def get_feature_names(self, input_features=None):
        d = getattr(self, "n_features_in_", None)
        if input_features is None:
            if d is None:
                raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet. "
                                     "Call 'fit' with appropriate arguments before using it.")
            input_features = [f"x{i}" for i in range(d)]
        inputs = list(input_features)
        fn = _native_lib(self.function_library).names(inputs)
        names = (["1"] if self.include_bias else []) + fn
        if self._grid is None:
            return names
        dn = [_pde.derivative_name(inputs[c], a, self._grid.names)
              for a in self._alphas for c in range(len(inputs))]
        mixed = [f + g for g in dn for f in fn] if self.include_interaction else []
        return names + dn + mixed

    def _check(self, x):
        d = getattr(self, "n_features_in_", None)
        if d is None:
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet. "
                                 "Call 'fit' with appropriate arguments before using it.")
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != d:
            raise ValueError(f"x has {x.shape[-1]} features, but the library was fitted with {d}")
        if self._grid is not None and x.ndim != self._grid.ndim + 2:
            raise ValueError(f"x has shape {x.shape}; with a {self._grid.ndim}-D spatial grid "
                             f"{type(self).__name__} needs (*spatial, time, coord) = "
                             f"{self._grid.ndim + 2} axes")
        return x


class PDELibrary(_FieldLib):
    """PySINDy 2.1.0 PDELibrary (PDE-01..04, PDE-06) over the native `sindy.PDELibrary`.
    `spatial_grid` (*space, n_dims) becomes a native rectilinear Grid; data are PySINDy fields
    (*space, time, coord). Without a spatial grid (derivative_order=0) it is the function
    library (plus a bias column) on (T, D) data, as upstream."""

    def __init__(self, function_library=None, derivative_order=0, spatial_grid=None,
                 temporal_grid=None, include_bias=False, include_interaction=True,
                 implicit_terms=False, multiindices=None, differentiation_method=FiniteDifference,
                 diff_kwargs={}, is_uniform=None, periodic=None):     # noqa: B006 (upstream)
        self._store(locals())
        if function_library is None:
            self.function_library = function_library = PolynomialLibrary(3, include_bias=False)
        if derivative_order < 0:
            raise ValueError("The derivative order must be >0")
        if is_uniform is not None or periodic is not None:
            warnings.warn("is_uniform and periodic have been deprecated."
                          "in favor of differetiation_method and diff_kwargs.", UserWarning)
        if (spatial_grid is not None and derivative_order == 0) or (
                spatial_grid is None and derivative_order != 0 and temporal_grid is None):
            raise ValueError("Spatial grid and the derivative order must be defined at the "
                             "same time if temporal_grid is not being used.")
        if implicit_terms or temporal_grid is not None:
            raise _nyi("IMP-04", "PDELibrary(implicit_terms=True, temporal_grid=...)")
        fnative = _native_lib(function_library)
        self._grid, self._alphas = None, []
        if spatial_grid is None:
            # ODE use: bias + function library, pointwise on (T, D)
            self.native = fnative if not include_bias else \
                _l.Concat((_l.Polynomial(0, include_bias=True), fnative))
            return
        g = np.asarray(spatial_grid, dtype=np.float64)
        g = g[:, None] if g.ndim == 1 else g
        n = g.ndim - 1
        method, order, per = _spatial_method(differentiation_method, diff_kwargs, "PDELibrary")
        self._grid = _pde.Grid(*_rectilinear(g, n, "spatial_grid"),
                               periodic=True if method == "spectral" else per,
                               names=_axis_names(n))
        self._alphas = _multiindices(n, derivative_order, multiindices)
        if not self._alphas:
            raise ValueError("no derivative multi-index: derivative_order and multiindices "
                             "give an empty derivative set")
        self.native = _pde.PDELibrary(fnative, derivative_order, include_bias,
                                      include_interaction, self._alphas, method, order)

    def get_spatial_grid(self):
        return self.spatial_grid

    def transform(self, x):
        if isinstance(x, (list, tuple)):
            return [self.transform(xi) for xi in x]
        if self._grid is None:
            return super().transform(x)
        x = self._check(x)
        return _from_canonical(self.native.transform_field(_to_canonical(x), self._grid))


class WeakPDELibrary(_FieldLib):
    """PySINDy 2.1.0 WeakPDELibrary (PDE-08/09/11) over the native `sindy.WeakPDELibrary`.
    `spatiotemporal_grid` (*space, time, n_dims + 1) gives the native spatial Grid and the
    sample times; K -> n_windows; H_xt (half-widths, physical units, order (*space, t)) ->
    window points 2 H / h + 1 per axis, widened with a warning to at least 2p+1 points (H_xt=None:
    the native default window); p is raised to
    the derivative order as upstream. Windows come from a native seed drawn from NumPy's
    global RNG at construction (upstream also draws its cells from the global RNG there)."""

    def __init__(self, function_library=None, derivative_order=0, spatiotemporal_grid=None,
                 include_bias=False, include_interaction=True, K=100, H_xt=None, p=4,
                 num_pts_per_domain=None, implicit_terms=False, multiindices=None,
                 differentiation_method=FiniteDifference, diff_kwargs={},   # noqa: B006
                 is_uniform=None, periodic=None):
        self._store(locals())
        if function_library is None:
            self.function_library = function_library = PolynomialLibrary(3, include_bias=False)
        if spatiotemporal_grid is None:
            raise ValueError("Spatiotemporal grid was not passed, and at least a 1D grid is "
                             "required, corresponding to the time base.")
        if num_pts_per_domain is not None:
            warnings.warn("The parameter num_pts_per_domain is now deprecated. This value will "
                          "be ignored by the library.")
        if is_uniform is not None or periodic is not None:
            warnings.warn("is_uniform and periodic have been deprecated."
                          "in favor of differetiation_method and diff_kwargs.", UserWarning)
        if implicit_terms:
            raise _nyi("IMP-05", "WeakPDELibrary(implicit_terms=True)")
        g = np.asarray(spatiotemporal_grid, dtype=np.float64)
        g = g.reshape(-1, 1) if g.ndim == 1 else g
        n_all = g.ndim - 1                         # spatial axes + time
        n = n_all - 1
        self._alphas = _multiindices(n, derivative_order, multiindices)
        if self._alphas:
            derivative_order = max(max(a) for a in self._alphas)
        # upstream validation (weak_pde_library.py _weak_form_setup), same messages
        coords = _rectilinear(g, n_all, "spatiotemporal_grid")
        L = np.array([c[-1] - c[0] for c in coords])
        H = None
        if H_xt is not None:
            H = np.full(n_all, float(H_xt)) if np.isscalar(H_xt) else \
                np.asarray(H_xt, dtype=np.float64)
            if len(H) != n_all:
                raise ValueError("The user-defined grid (spatiotemporal_grid) and the "
                                 "user-defined sizes of the subdomains for the weak form do "
                                 "not have the same # of spatiotemporal dimensions.")
            if np.any(H <= 0):
                raise ValueError("Values in H_xt must be a positive float.")
            if np.any(H >= L / 2.0):
                raise ValueError("2 * H_xt in some dimension is larger than the corresponding "
                                 "grid dimension.")
        if p < 0:
            raise ValueError("Poly degree of the spatial weights must be > 0")
        p = max(p, derivative_order)
        if K <= 0:
            raise ValueError("The number of subdomains must be > 0")
        self._times = coords[-1]
        self._seed = int(np.random.randint(0, 2**31 - 1))
        self._grid = None
        self.native = _Refuse("PDE-08", "WeakPDELibrary without spatial axes (weak ODE: "
                              "spatiotemporal_grid holds only time)")
        if n == 0:
            return
        method, order, per = _spatial_method(differentiation_method, diff_kwargs,
                                             "WeakPDELibrary")
        self._grid = _pde.Grid(*coords[:-1], periodic=True if method == "spectral" else per,
                               names=_axis_names(n))
        window = None
        if H is not None:          # native order (t, *space); upstream H_xt order (*space, t)
            h = np.array([(c[-1] - c[0]) / (c.size - 1) for c in coords])
            pts = [int(round(2 * Hk / hk)) + 1 for Hk, hk in zip(H, h)]
            lo = 2 * int(p) + 1     # native minimum (review M5-R5); upstream interpolates inside
            if min(pts) < lo:       # each subdomain instead, so small H_xt is legal upstream
                wide = [min(c.size, max(k, lo)) for k, c in zip(pts, coords)]
                warnings.warn(f"H_xt gives {pts} grid points per window (order (*space, t)); "
                              f"widened to {wide} (at least 2p+1 = {lo} points, the native "
                              "quadrature minimum)", UserWarning, stacklevel=2)
                pts = wide
            window = tuple([pts[-1]] + pts[:-1])
        self.native = _weak.WeakPDELibrary(
            _native_lib(function_library), derivative_order, include_bias, include_interaction,
            self._alphas or None, n_windows=int(K), window=window, p=int(p), seed=self._seed,
            method=method, order=order)

    def transform(self, x):
        """Weak features (K, n_features) per trajectory (upstream returns weak rows too)."""
        if isinstance(x, (list, tuple)):
            return [self.transform(xi) for xi in x]
        x = self._check(x)
        if self._grid is None:
            self.native.weak_rows                       # raises (PDE-08, weak ODE)
        return self.native.weak_rows(_to_canonical(x), self._times, self._grid)[0]

    def convert_u_dot_integral(self, u):
        if self._grid is None:
            self.native.weak_rows                       # raises (PDE-08, weak ODE)
        return self.native.weak_rows(_to_canonical(self._check(u)), self._times, self._grid)[1]


def _field_lib(lib):
    return isinstance(lib, _FieldLib) and lib._grid is not None


def _coerce_u(u, x):
    """Control coercion of PySINDy 2.1.0 (CTL-02): 1-D u of length n_samples → (n, 1); a scalar
    or a vector of controls is broadcast over time; then the sample counts must agree."""
    u = np.asarray(u, dtype=np.float64)
    n = x.shape[0]
    if u.ndim != x.ndim:
        if u.size % n == 0 and u.size:
            u = u.reshape(n, -1)
        else:
            try:
                u = np.broadcast_to(u.reshape(1, -1), (n, u.size)).copy()
            except ValueError as e:
                raise ValueError("Could not reshape control input to match the input data.") from e
    if u.shape[0] != n:
        raise ValueError(f"control variables u must have same number of time points as x. u has "
                         f"{u.shape[0]} time points and x has {n} time points")
    return u


def _split_names(feature_names, d, n_u):
    if feature_names is None:
        return None, None
    names = list(feature_names)
    if len(names) != d + n_u:
        raise ValueError(f"feature_names has {len(names)} entries for {d} states and {n_u} "
                         "controls")
    return names[:d], (names[d:] or None)


# ----------------------------------------------------------------------------- model
def _as_list(x):
    multi = isinstance(x, (list, tuple))
    xs = [np.asarray(xi, dtype=np.float64) for xi in (x if multi else [x])]
    return [xi[:, None] if xi.ndim == 1 else xi for xi in xs], multi


def _per(v, n, multi):
    if v is None:
        return [None] * n
    return list(v) if multi else [v]


class _Base(_Params):
    def _m(self):
        if self._model is None:
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet. "
                                 "Call 'fit' first.")
        return self._model

    def _after_fit(self, xs, n_u):
        m = self._model
        ens = m.ensemble if m.mode == "shared" else None
        self.optimizer._set_fit(m.coefficients(), m.support(), m.status.solver,
                                None if ens is None else ens["coef_list"])
        if isinstance(self.optimizer, STLSQ) and not np.all(np.any(m.support(), axis=0)):
            warnings.warn(f"Sparsity parameter is too big ({self.optimizer.threshold}) and "
                          "eliminated all coefficients")
        d = xs[0].shape[-1]
        if isinstance(self.feature_library, _Lib):
            self.feature_library.fit(xs[0] if not n_u and xs[0].ndim == 2 else
                                     np.ones((1, d + n_u)))
        self.feature_names = m.feature_names + m.control_names
        self.n_features_in_ = d + n_u
        self.n_output_features_ = len(m.terms)
        self.n_control_features_ = n_u

    def _controls(self, u, xs, multi):
        if u is None:
            return None, 0
        us = [_coerce_u(ui, xi) for ui, xi in zip(_per(u, len(xs), multi), xs)]
        return (us if multi else us[0]), us[0].shape[1]

    def _pred_u(self, x, u):
        self._m()
        if self.n_control_features_ == 0:
            if u is not None:
                warnings.warn("Control variables u were ignored because control variables were "
                              "not used when the model was fit")
            return None
        if u is None:
            raise TypeError("Model was fit using control variables, so u is required")
        return u

    def coefficients(self):
        return self._m().coefficients().T

    def get_feature_names(self):
        if getattr(self, "_field", None) is not None and isinstance(self.feature_library,
                                                                    _FieldLib):
            return self.feature_library.get_feature_names(self._m().feature_names)
        return self._m().term_names

    def equations(self, precision=3):
        return self._m()._equations(precision, None, pysindy=True)

    @property
    def complexity(self):
        return self._m().complexity


class SINDy(_Base):
    def __init__(self, optimizer=None, feature_library=None, differentiation_method=None, **kw):
        _v1("SINDy", kw, {"feature_names": "pass feature_names to fit()",
                          "t_default": "t is required in fit()",
                          "discrete_time": "use DiscreteSINDy (FEATURE_MATRIX DSC-01)"})
        self.optimizer = _native_opt(optimizer)
        self.feature_library = PolynomialLibrary() if feature_library is None else feature_library
        self.differentiation_method = _native_diff(differentiation_method)
        self._model = None
        self._field = None

    def _time_diff(self, ndim):
        """Native time differentiation; the method's axis must be PySINDy's time axis (-2)."""
        dm = self.differentiation_method
        ax = getattr(dm, "axis", -2)
        if _axis_of(ax, max(ndim, 2)) != max(ndim, 2) - 2:
            raise _nyi("DAT-09", f"{type(dm).__name__}(axis={ax}) as SINDy's differentiation "
                       f"method on {ndim}-D data: SINDy differentiates along the time axis -2")
        return dm._time_native()

    def _field_grid(self, x):
        """Native Grid when x is PySINDy field data (*space, time, coord), else None: PDE
        libraries carry their grid; a plain library on >= 3-D arrays is the pooled pointwise
        mode (DAT-10), whose grid coordinates are never used."""
        lib = self.feature_library
        if isinstance(lib, WeakPDELibrary) and lib._grid is None:
            lib.native.weak_rows                                    # raises (PDE-08)
        if _field_lib(lib):
            return lib._grid
        first = x[0] if isinstance(x, (list, tuple)) and len(x) else x
        nd = np.ndim(first)
        if nd >= 3:
            return _pde.Grid.uniform(np.shape(first)[:-2], 1.0, names=_axis_names(nd - 2))
        return None

    def _fit_fields(self, x, t, x_dot, u, feature_names, grid):
        multi = isinstance(x, (list, tuple))
        xs = [_to_canonical(xi) for xi in (x if multi else [x])]
        for xi in xs:
            if xi.ndim != grid.ndim + 2:
                raise ValueError(f"field of shape {_from_canonical(xi).shape}: with a "
                                 f"{grid.ndim}-D spatial grid the layout is (*spatial, time, "
                                 f"coord), {grid.ndim + 2} axes")
        lib = self.feature_library
        weak = isinstance(lib, WeakPDELibrary)
        if weak:     # upstream: the weak target uses the grid's times, not t (PDE-11)
            kw = {"t": lib._times}
        else:
            ts = (list(t) if isinstance(t, (list, tuple)) else [t] * len(xs)) if multi else [t]
            times = [_dt_of(ti, xi.shape[0]) for ti, xi in zip(ts, xs)]
            kw = {"dt": times} if all(np.ndim(h) == 0 for h in times) else \
                {"t": [h if np.ndim(h) else h * np.arange(xi.shape[0])
                       for h, xi in zip(times, xs)]}
            if not multi:
                kw = {k: v[0] for k, v in kw.items()}
        d = xs[0].shape[-1]
        names = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(d)]
        xd = None if x_dot is None else ([_to_canonical(v) for v in x_dot] if multi
                                         else _to_canonical(x_dot))
        native_lib = lib.native if _field_lib(lib) else _native_lib(lib)
        self._model = _SINDy(native_lib, self.optimizer._fit_native(),
                             self._time_diff(xs[0].ndim))
        with _reemit():
            self._model.fit(xs if multi else xs[0], x_dot=xd, feature_names=names, u=u,
                            grid=grid, **kw)
        self._field = grid
        self._after_fit(xs, 0)
        return self

    def fit(self, x, t, x_dot=None, u=None, feature_names=None, **kw):
        _v1("SINDy.fit", kw, {"multiple_trajectories": "pass a list of trajectories",
                              "unbias": "set unbias on the optimizer",
                              "quiet": "removed", "ensemble": "use EnsembleOptimizer (ENS-01, M5)"})
        grid = self._field_grid(x)
        if grid is not None:
            return self._fit_fields(x, t, x_dot, u, feature_names, grid)
        self._field = None
        xs, multi = _as_list(x)
        ts = (list(t) if isinstance(t, (list, tuple)) else [t] * len(xs)) if multi else [t]
        times = [_dt_of(ti, xi.shape[0]) for ti, xi in zip(ts, xs)]
        us, n_u = self._controls(u, xs, multi)
        names, cnames = _split_names(feature_names, xs[0].shape[1], n_u)
        lib = _native_lib(self.feature_library)
        self._model = _SINDy(lib, self.optimizer._fit_native(), self._time_diff(2))
        kw = {"dt": times} if all(np.ndim(h) == 0 for h in times) else \
            {"t": [h if np.ndim(h) else h * np.arange(xi.shape[0]) for h, xi in zip(times, xs)]}
        if not multi:
            kw = {k: v[0] for k, v in kw.items()}
        with _reemit():
            self._model.fit(xs if multi else xs[0], x_dot=x_dot, feature_names=names, u=us,
                            control_names=cnames, **kw)
        self._after_fit(xs, n_u)
        return self

    def predict(self, x, u=None):
        u = self._pred_u(x, u)
        if self._field is not None:
            # grid-shaped (*spatial, time, coord) as the input (PDE-07; DAT-10 keeps the layout;
            # weak models are evaluated pointwise with the strong form of their terms)
            if isinstance(x, (list, tuple)):
                return [_from_canonical(self._m().predict_derivative(_to_canonical(xi)))
                        for xi in x]
            return _from_canonical(self._m().predict_derivative(_to_canonical(x)))
        if u is None:
            return self._m().predict_derivative(x)
        if isinstance(x, (list, tuple)):
            return [self._m().predict_derivative(xi, u=_coerce_u(ui, np.asarray(xi)))
                    for xi, ui in zip(x, u)]
        return self._m().predict_derivative(x, u=_coerce_u(u, np.asarray(x).reshape(len(x), -1)))

    def print(self, lhs=None, precision=3, **kwargs):
        names = lhs if lhs is not None else [f"({n})'" for n in self._m().feature_names]
        for name, eq in zip(names, self.equations(precision)):
            print(f"{name} = {eq}", **kwargs)

    def score(self, x, t, x_dot=None, u=None, metric=r2_score, **metric_kws):
        """PySINDy semantics: predict on the raw state, target from the differentiation method
        (which may smooth) or x_dot; rows with NaN are dropped (CA-5.15 is reproduced)."""
        if isinstance(x, (list, tuple)):
            ts = t if isinstance(t, (list, tuple)) else [t] * len(x)
            xds = x_dot if x_dot is not None else [None] * len(x)
            us = u if u is not None else [None] * len(x)
            pairs = [self._score_parts(xi, ti, xdi, ui) for xi, ti, xdi, ui in zip(x, ts, xds, us)]
            yt, yp = np.vstack([p[0] for p in pairs]), np.vstack([p[1] for p in pairs])
        else:
            yt, yp = self._score_parts(x, t, x_dot, u)
        return metric(yt, yp, **metric_kws)

    def _score_parts(self, x, t, x_dot, u):
        if self._field is not None:
            return self._score_field_parts(x, t, x_dot)
        x = np.asarray(x, dtype=np.float64)
        x = x[:, None] if x.ndim == 1 else x
        pred = self.predict(x, u)
        xd = np.asarray(x_dot, dtype=np.float64).reshape(len(x), -1) if x_dot is not None else \
            self.differentiation_method._apply(x, t)[0]
        keep = np.all(np.isfinite(xd), axis=1) & np.all(np.isfinite(pred), axis=1)
        return xd[keep], pred[keep]

    def _score_field_parts(self, x, t, x_dot):
        """Fields: pointwise prediction on the raw field against the time derivative of the
        field (or x_dot), pooled over grid points; weak models are scored pointwise too."""
        xc = _to_canonical(x)
        pred = self._m().predict_derivative(xc)
        if x_dot is not None:
            xd = _to_canonical(x_dot).reshape(xc.shape)
        else:
            if isinstance(self.feature_library, WeakPDELibrary):
                t = self.feature_library._times
            flat = xc.reshape(xc.shape[0], -1)
            xd = self._time_diff(xc.ndim).apply(flat, _dt_of(t, xc.shape[0]))[0].reshape(xc.shape)
        d = xc.shape[-1]
        xd, pred = xd.reshape(-1, d), pred.reshape(-1, d)
        keep = np.all(np.isfinite(xd), axis=1) & np.all(np.isfinite(pred), axis=1)
        return xd[keep], pred[keep]

    def simulate(self, x0, t, u=None, integrator="solve_ivp", interpolator=None,
                 integrator_kws=None, interpolator_kws=None):
        """States at every time in t, row 0 = x0 (PySINDy layout). Failure → warning + NaN rows.
        With sampled controls (not callable) the upstream policy is kept: cubic interp1d with
        extrapolation (or interpolator(t, u, **interpolator_kws)) and the last time dropped."""
        m = self._m()
        if np.ndim(t) == 0:
            raise ValueError("For continuous time model, t must be an array of time points at "
                             "which to simulate")
        t = np.asarray(t, dtype=np.float64)
        u_fun = None
        if u is None or self.n_control_features_ == 0:
            if u is not None:
                warnings.warn("Control variables u were ignored because control variables were "
                              "not used when the model was fit")
            if self.n_control_features_:
                raise TypeError("Model was fit using control variables, so u is required")
        elif callable(u):
            u_fun = u
        else:
            if interpolator is None:
                from scipy.interpolate import interp1d
                u_fun = interp1d(t, u, axis=0, kind="cubic", fill_value="extrapolate")
            else:
                u_fun = interpolator(t, u, **(interpolator_kws or {}))
            t = t[:-1]
            warnings.warn("Last time point dropped in simulation because interpolation of "
                          "control input was used. To avoid this, pass in a callable for u.")
        if integrator == "odeint":
            # SIM-02: mapped onto LSODA; odeint's rtol/atol are honoured, other odeint options
            # are refused (default tolerances 1.49012e-8 as scipy odeint).
            user = dict(integrator_kws or {})
            user.pop("method", None)        # upstream's default dict carries method="LSODA"
            kws = {"method": "LSODA", "rtol": user.pop("rtol", 1.49012e-8),
                   "atol": user.pop("atol", 1.49012e-8)}
            if user:
                raise _nyi("SIM-02", f"odeint options {sorted(user)}")
            warnings.warn(f"integrator='odeint' is mapped onto solve_ivp LSODA "
                          f"(rtol={kws['rtol']:g}, atol={kws['atol']:g})")
        elif integrator == "solve_ivp":
            # upstream default dict when integrator_kws is None; otherwise solve_ivp's own
            # defaults (rtol=1e-3, atol=1e-6) for anything the user leaves out
            kws = {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12} if integrator_kws is None \
                else {"rtol": 1e-3, "atol": 1e-6, **integrator_kws}
        else:
            raise ValueError("Integrator not supported, exiting")
        method = kws.pop("method", "RK45")
        rhs = m.rhs() if u_fun is None else \
            m.rhs(u=lambda tt: np.asarray(u_fun(tt), dtype=np.float64).reshape(-1))
        f = _simulate(rhs, x0, t, method=method, **kws)
        if not f.status.ok:
            warnings.warn(f"simulation failed: {f.status.message}; rows after "
                          f"t={f.status.t_last_valid} are NaN")
        return f.states


class DiscreteSINDy(_Base):
    """PySINDy 2.1.0 DiscreteSINDy (DSC-01..05, PRT-03): fit(x, t, x_next=None, u=None,
    feature_names=None) with `t` validated-as-present but unused, simulate(x0, t: int, u,
    stop_condition) with row 0 = x0, score(x, t, u, x_next, metric) in upstream order."""

    def __init__(self, optimizer=None, feature_library=None):
        self.optimizer = _native_opt(optimizer)
        self.feature_library = PolynomialLibrary() if feature_library is None else feature_library
        self._model = None

    def fit(self, x, t=None, x_next=None, u=None, feature_names=None):
        xs, multi = _as_list(x)
        us, n_u = self._controls(u, xs, multi)
        names, cnames = _split_names(feature_names, xs[0].shape[1], n_u)
        nx = None if x_next is None else (
            [np.asarray(v, dtype=np.float64).reshape(len(v), -1) for v in x_next] if multi
            else np.asarray(x_next, dtype=np.float64).reshape(len(x_next), -1))
        self._model = _DiscreteSINDy(_native_lib(self.feature_library),
                                     self.optimizer._fit_native())
        with _reemit():
            self._model.fit(xs if multi else xs[0], x_next=nx, feature_names=names, u=us,
                            control_names=cnames)
        self._after_fit(xs, n_u)
        return self

    def predict(self, x, u=None):
        u = self._pred_u(x, u)
        if u is None:
            return self._m().predict_next(x)
        if isinstance(x, (list, tuple)):
            return [self._m().predict_next(xi, u=_coerce_u(ui, np.asarray(xi)))
                    for xi, ui in zip(x, u)]
        return self._m().predict_next(x, u=_coerce_u(u, np.asarray(x).reshape(len(x), -1)))

    def print(self, precision=3, **kwargs):
        for n, eq in zip(self._m().feature_names, self.equations(precision)):
            print(f"({n})[k+1] = {eq}", **kwargs)

    def score(self, x, t=None, u=None, x_next=None, metric=r2_score, **metric_kws):
        xs, multi = _as_list(x)
        us = _per(u, len(xs), multi)
        nxs = _per(x_next, len(xs), multi)
        yt, yp = [], []
        for xi, ui, ni in zip(xs, us, nxs):
            pred = self.predict(xi, ui)
            if ni is None:
                yt.append(xi[1:]); yp.append(pred[:-1])
            else:
                yt.append(np.asarray(ni, dtype=np.float64).reshape(len(ni), -1)); yp.append(pred)
        return metric(np.vstack(yt), np.vstack(yp), **metric_kws)

    def simulate(self, x0, t, u=None, stop_condition=None):
        """t: number of rows to return (row 0 = x0); u[i-1] drives step i; with a stop
        condition the rows up to and including the stopping state are returned."""
        m = self._m()
        if u is None and self.n_control_features_ > 0:
            raise TypeError("Model was fit using control variables, so u is required")
        if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or t <= 0:
            raise ValueError(" t must be an integer")
        if t == 1:
            return np.asarray(x0, dtype=np.float64).reshape(1, -1)
        if u is not None and self.n_control_features_ == 0:
            warnings.warn("Control variables u were ignored because control variables were "
                          "not used when the model was fit")
            u = None
        uu = None if u is None else np.asarray(u, dtype=np.float64).reshape(len(u), -1)[:t - 1]
        # upstream iterates without a divergence bound (review M4 M-4): no max_abs here; a
        # non-finite state still ends the rollout (NaN rows after it) and is reported.
        f = m._rollout(np.asarray(x0, dtype=np.float64).ravel(), int(t) - 1, u=uu,
                       include_initial=True, stop=stop_condition, max_abs=np.inf)
        stopped = stop_condition is not None and "stop" in f.status.message
        if not f.status.ok and not stopped:
            warnings.warn(f"DiscreteSINDy.simulate: {f.status.message}; later rows are NaN")
        return f.states[:f.status.n_valid] if stopped else f.states


# ----------------------------------------------------------------------------- utils (UTL-09)
def _check_weight(x, w):
    if isinstance(w, np.ndarray) and w.ndim:
        if w.shape != np.shape(x):
            raise ValueError(f"Invalid shape for 'regularization_weight': {w.shape}. "
                             f"Must be the same shape as x: {np.shape(x)}.")
    elif not np.isscalar(w) or isinstance(w, (bool, np.bool_, str)):
        raise ValueError("'regularization_weight' must be a scalar")   # numpy scalars accepted


def _reg_name(name):
    n = name.lower()
    n = n[len("weighted_"):] if n.startswith("weighted_") else n
    if n not in ("l0", "l1", "l2"):
        raise KeyError(name)
    return n


def get_prox(regularization):
    n = _reg_name(regularization)

    def f(x, regularization_weight):
        _check_weight(x, regularization_weight)
        return _o.prox(n, np.asarray(x), regularization_weight)
    return f


def get_regularization(regularization):
    n = _reg_name(regularization)

    def f(x, regularization_weight):
        _check_weight(x, regularization_weight)
        return _o.penalty(n, np.asarray(x), regularization_weight)
    return f
