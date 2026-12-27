"""Small PySINDy-2.1.0-shaped layer over the native package (FEATURE_MATRIX PR-27, Q-02 (c)).

    from sindy.compat import pysindy as ps
    model = ps.SINDy(feature_library=ps.PolynomialLibrary(3), optimizer=ps.STLSQ(threshold=0.1))
    model.fit(X, t=dt); model.print()

Covered: SINDy fit / predict / simulate / score / coefficients / equations / print /
get_feature_names / complexity; PolynomialLibrary, FourierLibrary, CustomLibrary,
IdentityLibrary, `+`; STLSQ, SR3, WrappedOptimizer(sklearn Lasso); FiniteDifference,
SmoothedFiniteDifference. Everything else raises an error naming its capability ID.

Documented differences from PySINDy 2.1.0:
* arrays are plain float64 ndarrays (no AxesArray, UTL-01);
* `simulate` never truncates silently: on integrator failure it warns and pads with NaN;
* SINDy-v1 keywords raise TypeError with the v2 replacement (Q-03);
* no scikit-learn estimator API (get_params / clone / GridSearchCV, Q-04, INT-03).
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np

from .. import differentiation as _d
from .. import libraries as _l
from .. import optimizers as _o
from ..model import NotFittedError, SINDy as _SINDy, r2_score
from ..simulate import simulate as _simulate

__all__ = ["SINDy", "PolynomialLibrary", "FourierLibrary", "CustomLibrary", "IdentityLibrary",
           "GeneralizedLibrary", "ConcatLibrary", "STLSQ", "SR3", "WrappedOptimizer",
           "FiniteDifference", "SmoothedFiniteDifference"]


def _nyi(cap, what):
    return NotImplementedError(f"{what} is not available in sindy.compat.pysindy "
                               f"(FEATURE_MATRIX {cap}).")


def _no_verbose(cls, verbose):
    if verbose:
        warnings.warn(f"{cls}(verbose=True): per-iteration printing is not provided; the fitted "
                      "model's status carries the iteration diagnostics (FEATURE_MATRIX OPT-11).")


# Upstream v2.1.0 public names this layer does not provide, with their capability rows.
_UNAVAILABLE = {
    "AxesArray": "UTL-01", "BaseDifferentiation": "DIF-01", "BaseOptimizer": "OPT-01",
    "ConstrainedSR3": "OPT-17", "DiscreteSINDy": "DSC-01", "EnsembleOptimizer": "ENS-01",
    "FROLS": "OPT-24", "MIOSR": "OPT-25", "PDELibrary": "PDE-01", "ParameterizedLibrary": "LIB-17",
    "SBR": "OPT-26", "SINDyDerivative": "DIF-11", "SINDyPI": "IMP-02", "SINDyPILibrary": "IMP-01",
    "SSR": "OPT-23", "SpectralDerivative": "DIF-10", "StableLinearSR3": "OPT-19",
    "TensoredLibrary": "LIB-04", "TrappingSR3": "OPT-20", "WeakPDELibrary": "PDE-08",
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
class _Lib:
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
        width = np.asarray(x).reshape(len(x), -1).shape[1]
        if d is not None and width != d:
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
        raise _nyi("LIB-04", "tensored libraries (lib1 * lib2, TensoredLibrary)")

    __rmul__ = __mul__


def _first(x):
    return x[0] if isinstance(x, (list, tuple)) else x


class PolynomialLibrary(_Lib):
    def __init__(self, degree=2, include_interaction=True, interaction_only=False,
                 include_bias=True, order="C", **kw):
        _v1("PolynomialLibrary", kw, {})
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
        self.native = _l.Fourier(n_frequencies, include_sin, include_cos)


class CustomLibrary(_Lib):
    def __init__(self, library_functions, function_names=None, interaction_only=True,
                 include_bias=False, **kw):
        _v1("CustomLibrary", kw, {})
        self.native = _l.Custom(library_functions, function_names, interaction_only, include_bias)


class ConcatLibrary(_Lib):
    def __init__(self, libraries: Sequence):
        self.libraries = list(libraries)
        if not self.libraries:
            raise ValueError("Empty or nil value were passed as libraries")
        self.native = _l.Concat(tuple(_native_lib(lib) for lib in self.libraries))


def GeneralizedLibrary(libraries, tensor_array=None, inputs_per_library=None,  # noqa: N802
                       exclude_libraries=()):
    """Only the concatenation case maps today (LIB-05); tensoring is LIB-04 (M4)."""
    if tensor_array is not None or inputs_per_library is not None or list(exclude_libraries):
        raise _nyi("LIB-04/LIB-05", "GeneralizedLibrary with tensor_array, inputs_per_library "
                   "or exclude_libraries")
    return ConcatLibrary(libraries)


def _native_lib(lib):
    if isinstance(lib, _Lib):
        return lib.native
    if isinstance(lib, _l.Library):
        return lib
    raise _nyi("MOD-11", f"library of type {type(lib).__name__}")


# ----------------------------------------------------------------------------- optimizers
class _Opt:
    native = None

    def fit(self, x, y):
        if self.native is None:
            raise _nyi("OPT-29", f"WrappedOptimizer({type(self.optimizer).__name__})")
        y = np.asarray(y, dtype=np.float64)
        y2 = y[:, None] if y.ndim == 1 else y
        res = self.native.fit(x, y2)
        _o.warn_if_not_converged(type(self).__name__, res.status)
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
    def fit(self, x, y):
        super().fit(x, y)
        if not np.all(np.any(self.ind_, axis=1)):        # upstream warns per eliminated target
            warnings.warn(f"Sparsity parameter is too big ({self.threshold}) and eliminated all "
                          "coefficients")
        return self

    def __init__(self, threshold=0.1, alpha=0.05, max_iter=20, ridge_kw=None,
                 normalize_columns=False, copy_X=True, initial_guess=None, verbose=False,
                 sparse_ind=None, unbias=True, **kw):
        _v1("STLSQ", kw, {})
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
        self.optimizer = optimizer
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
    if np.ndim(t) == 0:
        return float(t)
    from .._validate import time_step
    return time_step(n, t=t)


class FiniteDifference:
    def __init__(self, order=2, d=1, axis=0, is_uniform=False, drop_endpoints=False,
                 periodic=False):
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


def _native_diff(d):
    if d is None:
        return FiniteDifference(axis=-2)
    if isinstance(d, FiniteDifference):
        return d
    raise _nyi("DIF-11", f"differentiation method of type {type(d).__name__}")


# ----------------------------------------------------------------------------- model
class SINDy:
    def __init__(self, optimizer=None, feature_library=None, differentiation_method=None, **kw):
        _v1("SINDy", kw, {"feature_names": "pass feature_names to fit()",
                          "t_default": "t is required in fit()",
                          "discrete_time": "use DiscreteSINDy (FEATURE_MATRIX DSC-01, M4)"})
        self.optimizer = _native_opt(optimizer)
        self.feature_library = PolynomialLibrary() if feature_library is None else feature_library
        self.differentiation_method = _native_diff(differentiation_method)
        self._model = None

    def fit(self, x, t, x_dot=None, u=None, feature_names=None, **kw):
        _v1("SINDy.fit", kw, {"multiple_trajectories": "pass a list of trajectories",
                              "unbias": "set unbias on the optimizer",
                              "quiet": "removed", "ensemble": "use EnsembleOptimizer (ENS-01, M5)"})
        if u is not None:
            raise _nyi("CTL-01", "control inputs u")
        multi = isinstance(x, (list, tuple))
        xs = list(x) if multi else [x]
        xs = [np.asarray(xi, dtype=np.float64) for xi in xs]
        xs = [xi[:, None] if xi.ndim == 1 else xi for xi in xs]
        if multi:
            ts = list(t) if isinstance(t, (list, tuple)) else [t] * len(xs)
        else:
            ts = [t]
        dts = [_dt_of(ti, xi.shape[0]) for ti, xi in zip(ts, xs)]
        lib = _native_lib(self.feature_library)
        self._model = _SINDy(lib, self.optimizer.native, self.differentiation_method.native)
        self._model.fit(xs if multi else xs[0], dt=dts if multi else dts[0],
                        x_dot=x_dot, feature_names=feature_names)
        m = self._model
        self.optimizer.coef_ = m.coefficients.T
        self.optimizer.ind_ = m.support.T
        self.optimizer.status_ = m.status.solver
        self.optimizer.intercept_ = 0.0
        if isinstance(self.optimizer, STLSQ) and not np.all(np.any(m.support, axis=0)):
            warnings.warn(f"Sparsity parameter is too big ({self.optimizer.threshold}) and "
                          "eliminated all coefficients")
        self.feature_library.fit(xs[0]) if isinstance(self.feature_library, _Lib) else None
        self.feature_names = m.feature_names
        self.n_features_in_ = xs[0].shape[1]
        self.n_output_features_ = len(m.terms)
        self.n_control_features_ = 0
        return self

    def _m(self):
        if self._model is None:
            raise NotFittedError("This SINDy instance is not fitted yet. Call 'fit' first.")
        return self._model

    def predict(self, x, u=None):
        if u is not None:
            warnings.warn("Control variables u were ignored because control variables were "
                          "not used when the model was fit")
        return self._m().predict_derivative(x)

    def coefficients(self):
        return self._m().coefficients.T

    def get_feature_names(self):
        return self._m().term_names

    def equations(self, precision=3):
        return self._m().equations(precision)

    def print(self, lhs=None, precision=3, **kwargs):
        names = lhs if lhs is not None else [f"({n})'" for n in self._m().feature_names]
        for name, eq in zip(names, self.equations(precision)):
            print(f"{name} = {eq}", **kwargs)

    @property
    def complexity(self):
        return self._m().complexity

    def score(self, x, t, x_dot=None, u=None, metric=r2_score, **metric_kws):
        """PySINDy semantics: predict on the raw state, target from the differentiation method
        (which may smooth) or x_dot; rows with NaN are dropped (CA-5.15 is reproduced)."""
        if u is not None:
            raise _nyi("CTL-01", "control inputs u")
        if isinstance(x, (list, tuple)):
            ts = t if isinstance(t, (list, tuple)) else [t] * len(x)
            xds = x_dot if x_dot is not None else [None] * len(x)
            pairs = [self._score_parts(xi, ti, xdi) for xi, ti, xdi in zip(x, ts, xds)]
            yt, yp = np.vstack([p[0] for p in pairs]), np.vstack([p[1] for p in pairs])
        else:
            yt, yp = self._score_parts(x, t, x_dot)
        return metric(yt, yp, **metric_kws)

    def _score_parts(self, x, t, x_dot):
        x = np.asarray(x, dtype=np.float64)
        x = x[:, None] if x.ndim == 1 else x
        pred = self.predict(x)
        xd = np.asarray(x_dot, dtype=np.float64).reshape(len(x), -1) if x_dot is not None else \
            self.differentiation_method._apply(x, t)[0]
        keep = np.all(np.isfinite(xd), axis=1) & np.all(np.isfinite(pred), axis=1)
        return xd[keep], pred[keep]

    def simulate(self, x0, t, u=None, integrator="solve_ivp", interpolator=None,
                 integrator_kws=None, interpolator_kws=None):
        """States at every time in t, row 0 = x0 (PySINDy layout). Failure → warning + NaN rows."""
        m = self._m()
        if u is not None:
            raise _nyi("CTL-04/CTL-05", "simulation with control inputs")
        if np.ndim(t) == 0:
            raise ValueError("For continuous time model, t must be an array of time points at "
                             "which to simulate")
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
        f = _simulate(m.rhs(), x0, t, method=method, **kws)
        if not f.status.ok:
            warnings.warn(f"simulation failed: {f.status.message}; rows after "
                          f"t={f.status.t_last_valid} are NaN")
        return f.states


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
