"""Boundary validation (CONTRACTS C1, C7). Inputs are never mutated."""
from __future__ import annotations

import numbers

import numpy as np

# Relative tolerance for accepting an explicit time array as uniformly sampled. Grids built with
# np.linspace or dt*np.arange differ from exact uniformity by a few ulps; anything larger is
# treated as irregular sampling, which is never silently assumed uniform (plan §6.2, DIF-05).
UNIFORM_RTOL = 1e-8


def unsupported(capability: str, what: str, milestone: str | None = None) -> NotImplementedError:
    """Actionable error naming the FEATURE_MATRIX capability (C7)."""
    when = f", planned for {milestone}" if milestone else ""
    return NotImplementedError(f"{what} is not supported (FEATURE_MATRIX {capability}{when}).")


def as_states(x, name: str = "x", min_samples: int = 1) -> np.ndarray:
    """Return a float64 (T, D) view or copy of one trajectory. 1-D input is one state variable."""
    if isinstance(x, (list, tuple)) and len(x) and np.ndim(x[0]) >= 1 and np.ndim(x[0]) != np.ndim(x) - 1:
        raise ValueError(f"{name}: ragged nested sequences are not a trajectory")
    try:
        import scipy.sparse as sp
        if sp.issparse(x):
            raise unsupported("LIB-10", "scipy.sparse input")
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        pass
    a = np.asarray(x)
    if a.dtype == object or not (np.issubdtype(a.dtype, np.number) or a.dtype == bool):
        raise TypeError(f"{name}: expected a numeric array, got dtype {a.dtype}")
    if np.iscomplexobj(a):
        raise TypeError(f"{name}: complex data is not supported")
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise unsupported("DAT-09/PR-04", f"{name} with shape {a.shape} (expected (T, D), a "
                          "list of them or (B, T, D); spatial PDE layouts)", "M5")
    a = a.astype(np.float64, copy=False)
    if a.shape[1] == 0:
        raise ValueError(f"{name}: has zero state variables")
    if a.shape[0] < min_samples:
        raise ValueError(f"{name}: needs at least {min_samples} samples, got {a.shape[0]}")
    if not np.all(np.isfinite(a)):
        bad = int(np.sum(~np.all(np.isfinite(a), axis=1)))
        raise ValueError(f"{name}: contains non-finite values in {bad} sample(s); missing data "
                         "is not supported (FEATURE_MATRIX DAT-08, PR-31)")
    return a


def positive_scalar(v, name: str) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
        raise TypeError(f"{name} must be a positive real scalar, got {type(v).__name__}")
    f = float(v)
    if not np.isfinite(f) or f <= 0:
        raise ValueError(f"{name} must be positive and finite, got {v!r}")
    return f


def sample_times(n: int, dt=None, t=None):
    """Resolve the sampling of one trajectory of n samples: returns (h, t_array).

    h is the uniform step (dt, or the step of a time array that is uniform to UNIFORM_RTOL) or
    None for an irregular grid; t_array is the validated time array (None when dt was given).
    Irregular grids are accepted and never treated as uniform (plan §6.2, PR-05)."""
    if (dt is None) == (t is None):
        raise ValueError("pass exactly one of dt (sampling interval) or t (sample times)")
    if dt is not None:
        if np.ndim(dt) != 0:
            raise TypeError("dt must be a scalar; pass sample times as t=")
        return positive_scalar(dt, "dt"), None
    tt = np.asarray(t, dtype=np.float64)
    if tt.ndim == 0:
        raise TypeError("t must be an array of sample times; pass a scalar interval as dt=")
    if tt.ndim != 1 or tt.shape[0] != n:
        raise ValueError(f"t must be 1-D with one time per sample ({n}), got shape {tt.shape}")
    if n < 2:
        raise ValueError("at least two samples are needed to define the sampling")
    if not np.all(np.isfinite(tt)):
        raise ValueError("t contains non-finite values")
    d = np.diff(tt)
    if np.any(d <= 0):
        raise ValueError("t must be strictly increasing")
    h = (tt[-1] - tt[0]) / (n - 1)
    return (float(h) if np.max(np.abs(d - h)) <= UNIFORM_RTOL * h else None), tt


def time_step(n: int, dt=None, t=None) -> float:
    """Resolve the sampling interval of one uniformly sampled trajectory of n samples.

    Exactly one of `dt` (positive scalar) or `t` (strictly increasing array of length n) is
    required. A time array is accepted only if it is uniform to UNIFORM_RTOL; irregular grids
    raise (DAT-03 / DIF-04, planned M4)."""
    if (dt is None) == (t is None):
        raise ValueError("pass exactly one of dt (sampling interval) or t (sample times)")
    if dt is not None:
        if np.ndim(dt) != 0:
            raise TypeError("dt must be a scalar; pass sample times as t=")
        return positive_scalar(dt, "dt")
    tt = np.asarray(t, dtype=np.float64)
    if tt.ndim == 0:
        raise TypeError("t must be an array of sample times; pass a scalar interval as dt=")
    if tt.ndim != 1 or tt.shape[0] != n:
        raise ValueError(f"t must be 1-D with one time per sample ({n}), got shape {tt.shape}")
    if n < 2:
        raise ValueError("at least two samples are needed to infer the sampling interval")
    if not np.all(np.isfinite(tt)):
        raise ValueError("t contains non-finite values")
    d = np.diff(tt)
    if np.any(d <= 0):
        raise ValueError("t must be strictly increasing")
    h = (tt[-1] - tt[0]) / (n - 1)
    if np.max(np.abs(d - h)) > UNIFORM_RTOL * h:
        raise unsupported("DAT-03/DIF-04", "irregularly sampled t (max deviation "
                          f"{np.max(np.abs(d - h)) / h:.2e} of the mean step)", "M4")
    return float(h)


def names(feature_names, d: int, default: str = "x") -> list[str]:
    if feature_names is None:
        return [f"{default}{i}" for i in range(d)]
    out = [str(s) for s in feature_names]
    if len(out) != d:
        raise ValueError(f"feature_names has {len(out)} entries for {d} state variables")
    if len(set(out)) != len(out):
        raise ValueError(f"feature_names must be unique, got {out}")
    return out
