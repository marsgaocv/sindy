"""Small PySINDy-2.1.0-shaped layer over the native package (FEATURE_MATRIX PR-27, Q-02 (c)).

    from sindy.compat import pysindy as ps
    model = ps.SINDy(feature_library=ps.PolynomialLibrary(3), optimizer=ps.STLSQ(threshold=0.1))
    model.fit(X, t=dt); model.print()

Covered: SINDy and DiscreteSINDy fit / predict / simulate / score / coefficients / equations /
print / get_feature_names / complexity, with controls `u` and multiple trajectories;
PolynomialLibrary, FourierLibrary, CustomLibrary, IdentityLibrary, `+`, `*` / TensoredLibrary,
GeneralizedLibrary; STLSQ, SR3, WrappedOptimizer(sklearn Lasso); FiniteDifference (uniform and
non-uniform t), SmoothedFiniteDifference, SINDyDerivative(kind="savitzky_golay").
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
  (upstream fits an underdetermined local polynomial; DIF-13).
Kept for parity although the native API differs: `simulate` with sampled controls interpolates
by cubic spline with extrapolation and drops the last time point with a warning (CTL-05).
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np

from .. import differentiation as _d
from .. import libraries as _l
from .. import optimizers as _o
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
           "SINDyDerivative"]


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
    "ConstrainedSR3": "OPT-17", "EnsembleOptimizer": "ENS-01",
    "FROLS": "OPT-24", "MIOSR": "OPT-25", "PDELibrary": "PDE-01", "ParameterizedLibrary": "LIB-17",
    "SBR": "OPT-26", "SINDyPI": "IMP-02", "SINDyPILibrary": "IMP-01",
    "SSR": "OPT-23", "SpectralDerivative": "DIF-10", "StableLinearSR3": "OPT-19",
    "TrappingSR3": "OPT-20", "WeakPDELibrary": "PDE-08",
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


def _native_lib(lib):
    if isinstance(lib, _Lib):
        return lib.native
    if isinstance(lib, _l.Library):
        return lib
    raise _nyi("MOD-11", f"library of type {type(lib).__name__}")


# ----------------------------------------------------------------------------- optimizers
class _Opt(_Params):
    native = None

    def fit(self, x, y, sample_weight=None):
        self._refresh()
        if self.native is None:
            raise _nyi("OPT-29", f"WrappedOptimizer({type(self.optimizer).__name__})")
        y = np.asarray(y, dtype=np.float64)
        y2 = y[:, None] if y.ndim == 1 else y
        if sample_weight is not None:            # upstream broadcasts a scalar weight
            sample_weight = np.broadcast_to(np.asarray(sample_weight, dtype=np.float64),
                                            (np.shape(x)[0],))
        if sample_weight is not None and isinstance(self, WrappedOptimizer):
            # upstream rescales rows by sqrt(w) and fits the wrapped regressor unweighted, so
            # the Lasso objective is normalized by N, not by sum(w) (review M4 m-2)
            r = np.sqrt(sample_weight)[:, None]
            res = self.native.fit(np.asarray(x, dtype=np.float64) * r, y2 * r)
        else:
            res = self.native.fit(x, y2, sample_weight=sample_weight)
        _warn_not_converged(type(self).__name__, res.status)
        self.coef_ = res.coef.T.copy()          # upstream convention (n_targets, n_features)
        self.ind_ = res.support.T.copy()
        self.status_ = res.status
        self.iters = res.status.iterations
        self.intercept_ = 0.0
        return self

    def predict(self, x):
        return np.asarray(x, dtype=np.float64) @ self.coef_.T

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
        if sparse_ind is not None:
            raise _nyi("OPT-10", "sparse_ind")
        if threshold < 0:
            raise ValueError("threshold cannot be negative")
        if alpha < 0:
            raise ValueError("alpha cannot be negative")
        self.threshold, self.alpha = threshold, alpha
        g = None if initial_guess is None else np.atleast_2d(initial_guess).T
        self.native = _o.STLSQ(threshold, alpha, max_iter, normalize_columns, unbias, g)


class SR3(_Opt):
    def __init__(self, reg_weight_lam=0.005, regularizer="L0", relax_coeff_nu=1.0, tol=1e-5,
                 trimming_fraction=0.0, trimming_step_size=1.0, max_iter=30, copy_X=True,
                 initial_guess=None, normalize_columns=False, verbose=False, unbias=False, **kw):
        _v1("SR3", kw, {"threshold": "use reg_weight_lam = threshold**2 / (2 * relax_coeff_nu) "
                        "for L0 (SR3.calculate_l0_weight)", "nu": "renamed relax_coeff_nu",
                        "thresholder": "renamed regularizer"})
        self._store(locals())
        _no_verbose("SR3", verbose)
        if trimming_fraction:
            raise _nyi("OPT-14", "SR3 trimming")
        if regularizer.lower() not in ("l0", "l1", "l2"):
            if regularizer.lower().startswith("weighted_"):
                raise _nyi("OPT-13", "weighted SR3 regularizers")
            raise NotImplementedError("Please use a valid thresholder, l0, l1, l2, "
                                      "weighted_l0, weighted_l1, weighted_l2.")
        if np.ndim(reg_weight_lam) != 0:
            raise _nyi("OPT-13", "weighted SR3 regularizers")
        g = None if initial_guess is None else np.atleast_2d(initial_guess).T
        self.native = _o.SR3(float(reg_weight_lam), regularizer.lower(), relax_coeff_nu, tol,
                             max_iter, normalize_columns, unbias, g)

    @staticmethod
    def calculate_l0_weight(threshold, relax_coeff_nu):
        return _o.SR3.l0_weight(threshold, relax_coeff_nu)


class WrappedOptimizer(_Opt):
    """Maps a scikit-learn `Lasso(fit_intercept=False)` onto the native Lasso (OPT-27/28).
    scikit-learn itself is never imported; the regressor's parameters are read by name.
    Other regressors can be constructed (upstream builds them in test parametrizations) but
    fit() raises NotImplementedError naming OPT-29."""

    def __init__(self, optimizer, normalize_columns=False, unbias=True):
        self._store(locals())
        if type(optimizer).__name__ != "Lasso":
            self.native = None
            return
        p = optimizer.get_params()
        if p.get("fit_intercept", True):
            raise ValueError("use Lasso(fit_intercept=False): the intercept belongs to the library")
        if p.get("positive") or p.get("selection", "cyclic") != "cyclic":
            raise _nyi("OPT-29", "Lasso(positive=True) or random selection")
        self.native = _o.Lasso(p["alpha"], p["max_iter"], p["tol"], normalize_columns, unbias)


def _native_opt(opt):
    if opt is None:
        return STLSQ()
    if isinstance(opt, _Opt):
        return opt
    if type(opt).__name__ == "Lasso":         # raw sklearn Lasso: upstream fits it as-is, no unbias
        return WrappedOptimizer(opt, unbias=False)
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


class FiniteDifference(_Params):
    def __init__(self, order=2, d=1, axis=0, is_uniform=False, drop_endpoints=False,
                 periodic=False):
        self._store(locals())
        if periodic:
            raise _nyi("DIF-08", "periodic finite differences")
        if axis not in (0, -2):
            raise _nyi("DAT-09", f"FiniteDifference(axis={axis}) on (T, D) data")
        self.order, self.d, self.axis = order, d, axis
        self.native = _d.FiniteDifference(order, d, "drop" if drop_endpoints else "one_sided")

    def __call__(self, x, t=1):
        x = np.asarray(x, dtype=np.float64)
        x2 = x[:, None] if x.ndim == 1 else x
        x_dot, self.smoothed_x_ = self.native.apply(x2, _dt_of(t, x.shape[0]))
        if x.ndim == 1:
            x_dot, self.smoothed_x_ = x_dot[:, 0], self.smoothed_x_[:, 0]
        return x_dot

    _differentiate = __call__                     # upstream's private hook, used by its examples

    def _apply(self, x, t):
        return self.native.apply(x, _dt_of(t, np.asarray(x).shape[0]))


class SmoothedFiniteDifference(FiniteDifference):
    def __init__(self, smoother=None, smoother_kws=None, save_smooth=True, **fd_kws):
        super().__init__(**fd_kws)
        self.smoother, self.smoother_kws, self.save_smooth = smoother, smoother_kws, save_smooth
        kws = dict(smoother_kws or {})
        if smoother is not None and getattr(smoother, "__name__", "") != "savgol_filter":
            fn = smoother
            native_smoother = lambda x: fn(x, **kws)  # noqa: E731
            self.native = _d.SmoothedFiniteDifference(self.order, self.d, self.native.boundary,
                                                      regress_on_smoothed=save_smooth,
                                                      smoother=native_smoother)
        else:
            kws.pop("axis", None)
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
        if axis not in (0, -2):
            raise _nyi("DAT-09", f"SINDyDerivative(axis={axis}) on (T, D) data")
        extra = set(self.kwargs) - {"kind", "left", "right", "order", "iwindow"}
        if extra:
            raise _nyi("DIF-13", f"savitzky_golay options {sorted(extra)}")
        self.native = _d.SavitzkyGolay(self.kwargs["left"], self.kwargs["right"],
                                       self.kwargs["order"], self.kwargs.get("iwindow", False))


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
    if isinstance(d, FiniteDifference):
        return d
    raise _nyi("DIF-11", f"differentiation method of type {type(d).__name__}")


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
        self.optimizer.coef_ = m.coefficients.T
        self.optimizer.ind_ = m.support.T
        self.optimizer.status_ = m.status.solver
        self.optimizer.intercept_ = 0.0
        if isinstance(self.optimizer, STLSQ) and not np.all(np.any(m.support, axis=0)):
            warnings.warn(f"Sparsity parameter is too big ({self.optimizer.threshold}) and "
                          "eliminated all coefficients")
        if isinstance(self.feature_library, _Lib):
            self.feature_library.fit(xs[0] if not n_u else np.ones((1, xs[0].shape[1] + n_u)))
        self.feature_names = m.feature_names + m.control_names
        self.n_features_in_ = xs[0].shape[1] + n_u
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
        return self._m().coefficients.T

    def get_feature_names(self):
        return self._m().term_names

    def equations(self, precision=3):
        return self._m().equations(precision)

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

    def fit(self, x, t, x_dot=None, u=None, feature_names=None, **kw):
        _v1("SINDy.fit", kw, {"multiple_trajectories": "pass a list of trajectories",
                              "unbias": "set unbias on the optimizer",
                              "quiet": "removed", "ensemble": "use EnsembleOptimizer (ENS-01, M5)"})
        xs, multi = _as_list(x)
        ts = (list(t) if isinstance(t, (list, tuple)) else [t] * len(xs)) if multi else [t]
        times = [_dt_of(ti, xi.shape[0]) for ti, xi in zip(ts, xs)]
        us, n_u = self._controls(u, xs, multi)
        names, cnames = _split_names(feature_names, xs[0].shape[1], n_u)
        lib = _native_lib(self.feature_library)
        self._model = _SINDy(lib, self.optimizer.native, self.differentiation_method.native)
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
        x = np.asarray(x, dtype=np.float64)
        x = x[:, None] if x.ndim == 1 else x
        pred = self.predict(x, u)
        xd = np.asarray(x_dot, dtype=np.float64).reshape(len(x), -1) if x_dot is not None else \
            self.differentiation_method._apply(x, t)[0]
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
        self._model = _DiscreteSINDy(_native_lib(self.feature_library), self.optimizer.native)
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
        f = m.forecast(np.asarray(x0, dtype=np.float64).ravel(), int(t) - 1, u=uu,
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
