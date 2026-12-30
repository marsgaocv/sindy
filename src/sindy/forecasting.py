"""History, direct multi-step and context forecasting (plan §7.1; PR-09, PR-10, PR-11, PR-20).

The state path (`SINDy.forecast`, `DiscreteSINDy.forecast`) lives in sindy.model. This module adds

  HistoryModel       a discrete-time sparse map on causal delay coordinates
                     z_k = [y_k, y_{k-1}, ..., y_{k-L+1}] (plus the control u_k) -> y_{k+1};
  DirectForecaster   experimental: one sparse regression per horizon h, z_k -> y_{k+h};
  forecast           the context path: identify a model on each context alone, then forecast
                     `horizon` steps after its last sample.

Delay windows are built within each trajectory (never across a boundary) on a regular grid;
irregular sampling raises. Every forecast returns future samples only, as a Forecast (one
window) or BatchForecast (M windows) with per-member RolloutStatus: a diverging or non-finite
member is NaN from its first invalid step on and its status gives the last valid step; nothing
is silently truncated. Times are multiples of dt after the last observed sample (step indices
when the model was fitted without dt).

The module is named `forecasting` so that the top-level function `sindy.forecast` does not
shadow a submodule of the same name.
"""
from __future__ import annotations

import re
import time
import warnings
from dataclasses import dataclass

import numpy as np

from . import libraries as _lib
from . import optimizers as _opt
from ._validate import as_states, names as _names, sample_times
from .model import (DiscreteSINDy, NotFittedError, SINDy, _assemble, _is_multi, _is_step,
                    _map_controls, _same_step, _positive_steps, _retime, _controls, _per_trajectory,
                    _trajectories)
from .simulate import BatchForecast, Forecast, RolloutStatus, _as_array, iterate

KINDS = ("state", "discrete", "history")
DEFAULT_LAGS = 4            # frozen default history length for sindy.forecast(kind="history")


class ExperimentalWarning(UserWarning):
    """Emitted once per process on first use of an experimental feature."""


# ------------------------------------------------------------------ delay coordinates
def delay_windows(y, lags: int, reach: int = 1, step: int = 1):
    """Causal delay windows of ONE trajectory y (T, D).

    Returns (Z, target, k): Z[i] = [y_k, y_{k-s}, ..., y_{k-(L-1)s}] (N, L·D) with s = step,
    target[i] = y_{k+reach} (N, D) and the window ends k = (L-1)s, ..., T-1-reach
    (N = T - (L-1)s - reach, may be 0). Call it per trajectory and concatenate afterwards;
    windows never cross a boundary."""
    y = np.asarray(y, dtype=np.float64)
    first = (lags - 1) * step
    n = y.shape[0] - first - reach
    if n <= 0:
        return (np.empty((0, lags * y.shape[1])), np.empty((0, y.shape[1])),
                np.empty(0, dtype=int))
    k = np.arange(first, first + n)
    return np.hstack([y[k - j * step] for j in range(lags)]), y[k + reach], k


def _window_rows(lags: int, step: int = 1) -> int:
    """Raw samples spanned by one delay window: (L - 1)·step + 1."""
    return (int(lags) - 1) * int(step) + 1


def _positive_int(v, name):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
        raise ValueError(f"{name} must be a positive integer, got {v!r}")
    return int(v)


def _regular_step(ys, dt, t, multi):
    """The common sampling step of all trajectories, or None (no dt/t: discrete time)."""
    if dt is not None and t is not None:
        raise ValueError("pass at most one of dt or t")
    if dt is None and t is None:
        return None
    if dt is not None:
        if np.ndim(dt) != 0:
            raise ValueError("delay coordinates need one regular grid: dt must be a scalar")
        return sample_times(2, dt=dt)[0]
    if multi and isinstance(t, (list, tuple)):
        if len(t) != len(ys):
            raise ValueError("for a list of trajectories pass one t per trajectory")
        ts = list(t)
    else:
        ts = [t] * len(ys)
    hs = []
    for i, (yi, ti) in enumerate(zip(ys, ts)):
        h, _ = sample_times(yi.shape[0], t=ti)
        if h is None:
            raise ValueError(
                f"delay coordinates need a regular time grid, but t{f'[{i}]' if multi else ''} "
                "is irregularly sampled. Resample onto a uniform grid first, or use the state "
                "path (sindy.fit(x, t) and model.simulate(x0, target_times)), which accepts "
                "irregular sampling.")
        hs.append(h)
    if max(hs) - min(hs) > 1e-8 * hs[0]:
        raise ValueError(f"all trajectories must share one sampling step for delay coordinates, "
                         f"got steps between {min(hs):.6g} and {max(hs):.6g}")
    return hs[0]


class _DelayForecaster:
    """Shared validation and recursive rollout for models on causal delay windows."""
    lags = 1
    lag_step = 1

    @property
    def window_rows(self) -> int:
        """Raw samples a window spans, (lags - 1)·lag_step + 1: the rows that simulate(x0),
        predict_next and forecast(x) need."""
        return _window_rows(self.lags, self.lag_step)

    def _inputs_of(self, z):
        """Model inputs from window buffers (M, window_rows·D), newest first: every
        lag_step-th row (all of them when lag_step = 1)."""
        if self.lag_step == 1:
            return z
        d = self._m("n_obs")
        cols = np.concatenate([np.arange(j * self.lag_step * d, (j * self.lag_step + 1) * d)
                               for j in range(self.lags)])
        return z[:, cols]

    def __init__(self):
        self._meta = None

    def _prepare(self, y, dt, t, u, feature_names, control_names=None):
        ys, multi = _trajectories(y, "y")
        d = ys[0].shape[1]
        if any(yi.shape[1] != d for yi in ys):
            raise ValueError("all trajectories must have the same number of observed variables")
        us, n_u = _controls(_per_trajectory(u, len(ys), multi, "u"), ys, multi)
        if control_names is not None and not n_u:
            raise ValueError("control_names given without controls u")
        h = _regular_step(ys, dt, t, multi)
        names = _names(feature_names, d)
        cnames = _names(control_names, n_u, default="u") if n_u else []
        if set(names) & set(cnames):
            raise ValueError("observation and control names must differ")
        self._meta = {"dt": h, "n_obs": d, "n_control": n_u, "names": names,
                      "control_names": cnames, "n_trajectories": len(ys)}
        return ys, us, n_u, h, names, cnames

    def _m(self, key):
        if self._meta is None:
            raise NotFittedError(f"this {type(self).__name__} is not fitted yet; call fit() first")
        return self._meta[key]

    @property
    def dt(self):
        """Sampling step seen in fit (None: discrete time, forecast times are step indices)."""
        return self._m("dt")

    @property
    def feature_names(self) -> list[str]:
        return list(self._m("names"))

    @property
    def n_controls(self) -> int:
        return self._m("n_control")

    def delay_names(self) -> list[str]:
        """Names of the window inputs in regression order: y0[k], ..., y0[k-1], ..., u0[k]."""
        names, s = self._m("names"), self.lag_step
        out = [f"{n}[k]" if j == 0 else f"{n}[k-{j * s}]" for j in range(self.lags) for n in names]
        return out + [f"{c}[k]" for c in self._m("control_names")]

    def _window(self, window):
        """(M, R·D) window buffers (newest first) from a window (R, D) or (M, R, D) in time
        order (last row = newest observation), R = window_rows (= lags when lag_step = 1)."""
        d, lags = self._m("n_obs"), self.window_rows
        w = np.asarray(window, dtype=np.float64)
        if w.ndim == 1 and d == 1:
            w = w[:, None]
        single = w.ndim == 2
        w = w[None] if single else w
        if w.ndim != 3 or w.shape[1:] != (lags, d):
            raise ValueError(f"window must hold the last {lags} observation(s) in time order: "
                             f"shape ({lags}, {d}) or (M, {lags}, {d}), got {np.shape(window)}")
        if not np.all(np.isfinite(w)):
            raise ValueError("window must be finite")
        return w[:, ::-1, :].reshape(w.shape[0], lags * d), single

    def _iterate_windows(self, window, steps, u, step_fn, max_abs):
        """Iterate y_{k+1} = step_fn([z_k, u_k]) and shift the window; future samples only."""
        steps = _positive_int(steps, "steps")
        z0, single = self._window(window)
        m, d, n_u = z0.shape[0], self._m("n_obs"), self._m("n_control")
        uk = DiscreteSINDy._step_controls(u, m, steps, n_u)

        def step(k, z):
            zi = self._inputs_of(z)
            zu = zi if not n_u else np.hstack([zi, uk(k)])
            ok = np.all(np.isfinite(zu), axis=1)
            y = np.full((m, d), np.nan)
            if ok.any():
                y[ok] = step_fn(zu[ok])
            return np.hstack([y, z[:, :-d]]) if self.window_rows > 1 else y

        states, status = iterate(step, z0, steps, max_abs)
        h = self._m("dt")
        scale = 1.0 if h is None else h
        t = scale * np.arange(1, steps + 1, dtype=np.float64)
        st = tuple(RolloutStatus(s.ok, s.message, scale * (s.n_valid - 1), s.n_valid - 1, s.nfev)
                   for s in status)
        out = BatchForecast(t, states[:, 1:, :d], st)
        return out[0] if single else out

    def _base_summary(self, title, p):
        d, n_u, lags = self._m("n_obs"), self._m("n_control"), self.lags
        lines = [title,
                 f"delay coordinates: lags L={lags}"
                 + (f" spaced {self.lag_step} samples apart (window of {self.window_rows} "
                    "samples)" if self.lag_step != 1 else "")
                 + f", D={d} observed variable(s)"
                 + (f", {n_u} control(s)" if n_u else "")
                 + f", L·D + n_u = {lags * d + n_u} inputs",
                 f"data: {self._m('n_trajectories')} trajectory(ies), dt={self._m('dt')}"
                 + (" (discrete time)" if self._m("dt") is None else "")]
        if p is not None:
            growth = ", ".join(f"L={j}: {p(j)}" for j in range(1, max(lags, 4) + 1))
            lines.insert(2, f"features: P={p(lags)} (growth with L: {growth})")
        return lines


class _DelaySINDy(DiscreteSINDy):
    """DiscreteSINDy whose 'controls' are the lagged observations: inputs print as delays."""

    def _display_inputs(self, names, control_names):
        return [f"{n}[k]" for n in names] + list(control_names)


def _fit_delay_map(library, optimizer, z, targets, d, input_names, out_names):
    """Sparse regression targets ~ library(z) per trajectory block (lists), via DiscreteSINDy:
    the newest observation is the 'state', the lags (and controls) are its 'controls'."""
    m = _DelaySINDy(library, optimizer)
    lag = [zi[:, d:] for zi in z]
    m.fit([zi[:, :d] for zi in z], x_next=targets, feature_names=out_names,
          u=lag if lag[0].shape[1] else None,
          control_names=input_names[d:] if lag[0].shape[1] else None)
    return m


def _step_fn(model):
    """Map evaluating only the active terms of a fitted delay map (PR-14)."""
    coef = model._get("coef")
    cols, c = model._active(coef)
    feats = model._features(cols)
    return lambda zu: feats(zu) @ c


# ------------------------------------------------------------------ history
class HistoryModel(_DelayForecaster):
    """Discrete-time sparse model on causal delay coordinates (PR-09).

        y_{k+1} = Θ([y_k, y_{k-1}, ..., y_{k-L+1}, u_k]) Ξ

    lags: L >= 1 (L=1 is DiscreteSINDy on the observations). library, optimizer: as for
    SINDy (defaults Polynomial(2), STLSQ()); the library acts on the L·D (+ n_u) delay inputs,
    so P grows quickly with L (summary() shows the growth). Fit on the observed channels only
    for partial observation. lag_step: s >= 1 spaces the delays s samples apart,
    [y_k, y_{k-s}, ..., y_{k-(L-1)s}], so a window spans (L-1)s + 1 samples (window_rows) while
    the map still steps one sample ahead (s = 1, the default: consecutive samples)."""

    def __init__(self, lags: int, library=None, optimizer=None, lag_step: int = 1):
        super().__init__()
        self.lags = _positive_int(lags, "lags")
        self.lag_step = _positive_int(lag_step, "lag_step")
        self.library = _lib.Polynomial(2) if library is None else library
        self.optimizer = _opt.STLSQ() if optimizer is None else optimizer
        self._model = None

    def fit(self, y, dt=None, t=None, *, u=None, feature_names=None,
            control_names=None) -> "HistoryModel":
        """y: one trajectory (T, D), a list, or (B, T, D). dt (scalar) or a regular t; neither
        means discrete time (step indices). u: controls (T, n_u) per trajectory, u_k enters the
        window ending at k. Each trajectory needs at least window_rows + 1 samples
        (L + 1 when lag_step = 1)."""
        ys, us, n_u, _, names, _ = self._prepare(y, dt, t, u, feature_names, control_names)
        multi = _is_multi(y)
        z, tg = [], []
        r = self.window_rows
        for i, yi in enumerate(ys):
            zi, ti, k = delay_windows(yi, self.lags, step=self.lag_step)
            if zi.shape[0] == 0:
                raise ValueError(f"trajectory {i} has {yi.shape[0]} samples; lags={self.lags}"
                                 + (f" with lag_step={self.lag_step}" if self.lag_step != 1
                                    else "") + f" needs at least {r + 1}")
            z.append(zi if us is None else np.hstack([zi, us[i][k]]))
            tg.append(ti)
        self._model = _fit_delay_map(self.library, self.optimizer, z, tg, len(names),
                                     self.delay_names(), names)
        self.selection = None
        h = self._m("dt")
        self._meta["ends"] = {"x": [yi[-r:].copy() for yi in ys], "multi": multi,
                              "t": [(yi.shape[0] - 1) * (1.0 if h is None else h) for yi in ys]}
        return self

    def _fitted(self):
        if self._model is None:
            raise NotFittedError("this HistoryModel is not fitted yet; call fit() first")
        return self._model

    def coefficients(self, as_dict: bool = False):
        """A copy of Ξ (P, D): rows follow term_names, columns the observed variables.
        as_dict=True: {variable: {term: value}} with the nonzero coefficients only."""
        return self._fitted().coefficients(as_dict)

    def coefficient(self, equation: str, term: str) -> float:
        """One coefficient by name, e.g. model.coefficient("y0", "y0[k-1]"): equation is an
        observed variable (or "y0[k+1]" as printed), term a name from term_names."""
        return self._fitted().coefficient(equation, term)

    def support(self) -> np.ndarray:
        return self._fitted().support()

    @property
    def term_names(self) -> list[str]:
        """Library terms of the delay inputs, e.g. '1', 'y0[k]', 'y0[k-1]', 'y0[k] y0[k-1]'."""
        return self._fitted().term_names

    @property
    def status(self):
        return self._fitted().status

    @property
    def complexity(self) -> int:
        return self._fitted().complexity

    @property
    def n_features(self) -> int:
        return self._fitted().coefficients().shape[0]

    def equations(self, precision: int = 3) -> list:
        return self._fitted().equations(precision)

    def predict_next(self, windows, u=None):
        """One-step predictions y_{k+1} for windows (R, D) or (M, R, D), R = window_rows (= L
        when lag_step = 1) (u: (n_u,) or (M, n_u))."""
        z, single = self._window(windows)
        z = self._inputs_of(z)
        n_u = self._m("n_control")
        if n_u:
            if u is None:
                raise ValueError(f"the model was fitted with {n_u} control input(s); pass u=")
            z = np.hstack([z, np.broadcast_to(np.asarray(u, dtype=np.float64).reshape(-1, n_u),
                                              (z.shape[0], n_u))])
        elif u is not None:
            raise ValueError("the model was fitted without controls; u must be None")
        p = _step_fn(self._fitted())(z)
        return p[0] if single else p

    def _rollout(self, window, steps: int, *, u=None, max_abs: float = 1e10):
        """Roll forward `steps` steps from window = the last R = window_rows observations in
        time order, (R, D) -> Forecast or (M, R, D) -> BatchForecast. Future samples only.
        u: known future controls (steps, n_u) (or (M, steps, n_u)): u[j] is the control at the
        time of the j-th step's source, so u[0] belongs to the newest window sample; required
        (and only allowed) when the model was fitted with controls."""
        return self._iterate_windows(window, steps, u, _step_fn(self._fitted()), max_abs)

    # ------------------------------------------------------------------ API v2
    selection = None
    discrete = True
    mode = "shared"

    @property
    def state_names(self) -> list[str]:
        return self.feature_names

    @property
    def settings(self) -> dict:
        out = {"library": self.library, "optimizer": self.optimizer, "lags": self.lags}
        if self.lag_step != 1:
            out["lag_step"] = self.lag_step
        return out

    def _store_ends(self, xs, dt, t, multi):
        if t is not None:
            ts = list(t) if multi and isinstance(t, (list, tuple)) else [t] * len(xs)
            self._m("ends")["t"] = [float(np.asarray(ti, dtype=np.float64)[-1]) for ti in ts]

    def __call__(self, x, u=None, *, grid=None, all_pairs=False):
        """Next states x[k+1] for every window of R = window_rows consecutive rows of x (R = L
        when lag_step = 1): a trajectory (T, D) gives (T - R + 1, D); a batch or list gives one
        result per trajectory."""
        if grid is not None or all_pairs:
            raise ValueError("grid and all_pairs do not apply to delay models")
        multi = _is_multi(x)
        xs = list(x) if multi else [x]
        us = _per_trajectory(u, len(xs), multi, "u")
        outs, r = [], self.window_rows
        for xi, ui in zip(xs, us):
            xi = as_states(xi, "x")
            if xi.shape[0] < r:
                raise ValueError(f"need at least {self._rows_text()} rows, got {xi.shape[0]}")
            w = np.stack([xi[k - r + 1:k + 1] for k in range(r - 1, len(xi))])
            outs.append(self.predict_next(w, None if ui is None else
                                          as_states(ui, "u")[r - 1:]))
        return _assemble(outs, (len(xs),) if multi else None, isinstance(x, (list, tuple)))

    def _rows_text(self):
        return f"lags={self.lags}" if self.lag_step == 1 else \
            f"window_rows={self.window_rows} (lags={self.lags}, lag_step={self.lag_step})"

    def _step(self, given):
        h = self._m("dt")                 # given: one step per time array, None if irregular
        if h is not None and given and any(not _same_step(g, h) for g in given):
            raise ValueError(f"a discrete model is valid only at its fitted step dt={h}")
        if h is None and given and any(not _same_step(g, given[0]) for g in given):
            raise ValueError("t must be uniformly spaced: a delay model steps once per interval")
        return h if h is not None else (given[0] if given else 1.0)

    def simulate(self, x0, t=None, *, steps=None, u=None, stop=None, all_pairs: bool = False,
                 max_abs: float = 1e10):
        """Iterate from an initial window x0 of the last R = window_rows states in time order
        (R = L when lag_step = 1), (R, D) or a batch (M, R, D). Row 0 of the result is the
        newest window row. u: inputs, u[j] used for
        the step from row j (steps rows, or samples at all steps + 1 times)."""
        if stop is not None or all_pairs:
            raise ValueError("stop and all_pairs do not apply to delay models")
        if (steps is None) == (t is None):
            raise ValueError("pass exactly one of t or steps")
        if t is not None:
            tt = np.asarray(t, dtype=np.float64)
            h = self._step([sample_times(tt.size, t=tt)[0]])
            steps, t0 = tt.size - 1, float(tt[0])
        else:
            steps, t0, h = _positive_steps(steps), 0.0, self._step([])
        w = np.asarray(x0, dtype=np.float64)
        if w.ndim == 1 and self._m("n_obs") == 1:
            w = w[:, None]
        out = self._rollout(w, steps, u=_map_controls(u, steps), max_abs=max_abs)
        single = isinstance(out, Forecast)
        b = BatchForecast(out.t,
                          out.states[None] if single else out.states,
                          (out.status,) if single else out.status)
        first = (w[None] if single else w)[:, -1:, :]
        st = tuple(RolloutStatus(s.ok, s.message, t0 + s.t_last_valid + h, s.n_valid + 1,
                                 s.nfev) for s in b.status)
        res = BatchForecast(t0 + h * np.arange(steps + 1), np.concatenate([first, b.states], 1),
                            st)
        return res[0] if single else res

    def forecast(self, x=None, *, steps, t=None, u=None, all_pairs: bool = False,
                 max_abs: float = 1e10):
        """Continue observed trajectories from their last R = window_rows raw rows (R = L when
        lag_step = 1; x=None: the trajectories given to fit; a longer window uses its last R). Times: without t, a passed window's
        first sample is time 0, so a 100-sample window at dt=0.01 gives forecast times from
        1.00; pass t (the window's times) for absolute times. u: inputs at the last observation
        and each future step (steps + 1 rows, the last unused) or `steps` rows. Returns the
        future samples (.x, .t, .status; np.asarray(result) works)."""
        if all_pairs:
            raise ValueError("all_pairs does not apply to delay models")
        steps = _positive_steps(steps)
        if x is None:
            e = self._m("ends")
            if t is not None:
                raise ValueError("t= gives the sample times of x")
            rows, last, single, h = e["x"], e["t"], not e["multi"], self._step([])
        else:
            xs, multi = _trajectories(x, "x")
            given = []
            if _is_step(t):
                given = [float(t)]
            elif t is not None:
                ts = list(t) if multi and isinstance(t, (list, tuple)) else [t] * len(xs)
                given = [sample_times(xi.shape[0], t=ti)[0] for xi, ti in zip(xs, ts)]
            h = self._step(given)
            for xi in xs:
                if xi.shape[0] < self.window_rows:
                    raise ValueError(f"observations need at least {self._rows_text()} rows")
            if t is not None and not _is_step(t):
                last = [float(np.asarray(ti, dtype=float)[-1]) for ti in ts]
            else:
                last = [(xi.shape[0] - 1) * h for xi in xs]
            rows, single = [xi[-self.window_rows:] for xi in xs], not multi
        out = self._rollout(np.stack(rows), steps, u=_map_controls(u, steps),
                                    max_abs=max_abs)
        if self._m("dt") is None and h != 1.0:
            out = _retime(out, 0.0, h)
        if len(set(last)) == 1:
            out = _retime(out, last[0], 1.0)
        else:
            out = [_retime(out[i], last[i], 1.0) for i in range(len(rows))]
            out = BatchForecast(np.stack([f.t for f in out]), np.stack([f.states for f in out]),
                                tuple(f.status for f in out))
        return out[0] if single else out

    def summary(self, precision: int = 3) -> str:
        m = self._fitted()
        n_u, d = self._m("n_control"), self._m("n_obs")
        lines = self._base_summary(
            "delay model (discrete-time map on causal delay coordinates)",
            lambda j: self.library.n_terms(j * d + n_u))
        lines += [ln for ln in m.summary(precision).splitlines()[1:]
                  if not ln.startswith(("controls:", "data:", "targets:"))]
        lines.append(f"windows: {m.status.n_samples} delay windows (built within trajectories), "
                     "target x[k+1]")
        return "\n".join(lines)

    def __str__(self) -> str:
        if self._model is None:
            return repr(self)
        return "\n".join(f"{n}[k+1] = {eq}" for n, eq in zip(self.feature_names,
                                                             self.equations()))

    def __repr__(self) -> str:
        return (f"HistoryModel(lags={self.lags}, library={self.library!r}, "
                f"optimizer={self.optimizer!r}"
                + (f", lag_step={self.lag_step})" if self.lag_step != 1 else ")"))


# ------------------------------------------------------------------ direct (experimental)
_WARNED = set()


def _experimental(what):
    if what not in _WARNED:
        _WARNED.add(what)
        warnings.warn(f"{what} is experimental (plan §7.1): its interface and behaviour may "
                      "change, and it has not been validated against recursive rollout at "
                      "equal budgets yet.", ExperimentalWarning, stacklevel=3)


class DirectForecaster(_DelayForecaster):
    """Experimental direct multi-step forecaster (PR-11): one sparse regression per horizon,

        y_{k+h} = Θ(z_k) Ξ_h,   z_k = [y_k, ..., y_{k-L+1}],   h in horizons,

    on the same delay features as HistoryModel (for h=1 it is HistoryModel). Windows are
    built within trajectories; every horizon needs n_windows >= 2·P training windows. No
    controls (a direct map would need every future input up to k+h-1)."""

    def __init__(self, horizons, lags: int = 1, library=None, optimizer=None):
        _experimental("DirectForecaster")
        super().__init__()
        if isinstance(horizons, (int, np.integer)):
            horizons = [horizons]
        hs = sorted({_positive_int(h, "each horizon") for h in horizons})
        if not hs:
            raise ValueError("horizons must contain at least one positive integer")
        self.horizons = tuple(hs)
        self.lags = _positive_int(lags, "lags")
        self.library = _lib.Polynomial(2) if library is None else library
        self.optimizer = _opt.STLSQ() if optimizer is None else optimizer
        self._models = None

    def fit(self, y, dt=None, t=None, *, feature_names=None) -> "DirectForecaster":
        ys, _, _, _, names, _ = self._prepare(y, dt, t, None, feature_names)
        d = len(names)
        p = self.library.n_terms(self.lags * d)
        models, counts = {}, {}
        for h in self.horizons:
            z, tg = [], []
            for yi in ys:
                zi, ti, _ = delay_windows(yi, self.lags, reach=h)
                if zi.shape[0]:
                    z.append(zi)
                    tg.append(ti)
            n = sum(zi.shape[0] for zi in z)
            if n < 2 * p:
                raise ValueError(
                    f"horizon {h}: {n} training window(s) for P={p} features; direct regression "
                    f"needs at least 2·P = {2 * p}. Use fewer lags, a smaller library, shorter "
                    "horizons or more data.")
            models[h] = _fit_delay_map(self.library, self.optimizer, z, tg, d,
                                       self.delay_names(), names)
            counts[h] = n
        self._models, self._meta["n_windows"] = models, counts
        return self

    def _fitted(self):
        if self._models is None:
            raise NotFittedError("this DirectForecaster is not fitted yet; call fit() first")
        return self._models

    @property
    def coefficients(self) -> dict:
        """{horizon: Ξ_h (P, D)}."""
        return {h: m.coefficients() for h, m in self._fitted().items()}

    @property
    def term_names(self) -> list[str]:
        return next(iter(self._fitted().values())).term_names

    @property
    def n_windows(self) -> dict:
        """{horizon: number of training windows}."""
        self._fitted()
        return dict(self._meta["n_windows"])

    def equations(self, horizon: int, precision: int = 3) -> list:
        return self._model_for(horizon).equations(precision)

    def _model_for(self, h):
        models = self._fitted()
        if h not in models:
            raise ValueError(f"horizon {h} was not fitted; horizons are {self.horizons}")
        return models[h]

    def forecast(self, window, steps: int | None = None, *, max_abs: float = 1e10):
        """Predictions at every fitted horizon h <= steps (all horizons if steps is None) from
        window (L, D) -> Forecast or (M, L, D) -> BatchForecast; t = h·dt (or h). A member's
        status reports the first non-finite or out-of-bound horizon; later rows are NaN."""
        models = self._fitted()
        if steps is not None:
            steps = _positive_int(steps, "steps")
            if steps > self.horizons[-1]:
                raise ValueError(f"steps={steps} exceeds the largest fitted horizon "
                                 f"{self.horizons[-1]}; use HistoryModel for recursive rollout")
        hs = [h for h in self.horizons if steps is None or h <= steps]
        z, single = self._window(window)
        pred = np.stack([_step_fn(models[h])(z) for h in hs], axis=1)      # (M, H, D)
        scale = 1.0 if self._m("dt") is None else self._m("dt")
        t = scale * np.asarray(hs, dtype=np.float64)
        st = []
        with np.errstate(invalid="ignore"):
            bad = ~np.all(np.isfinite(pred), axis=2) | (np.max(np.abs(pred), axis=2) > max_abs)
        for i in range(pred.shape[0]):
            n = int(np.argmax(bad[i])) if bad[i].any() else len(hs)
            msg = "success"
            if n < len(hs):
                pred[i, n:] = np.nan
                msg = (f"non-finite or out-of-bound (|y| > {max_abs:.3g}) prediction at "
                       f"horizon {hs[n]}")
            st.append(RolloutStatus(n == len(hs), msg, float(t[n - 1]) if n else 0.0, n, len(hs)))
        out = BatchForecast(t, pred, tuple(st))
        return out[0] if single else out

    def summary(self, precision: int = 3) -> str:
        d = self._m("n_obs")
        lines = self._base_summary("DirectForecaster (EXPERIMENTAL; one sparse map per horizon)",
                                   lambda j: self.library.n_terms(j * d))
        lines.append(f"horizons: {list(self.horizons)}; training windows per horizon: "
                     f"{self.n_windows}")
        for h in self.horizons[:3]:
            for n, eq in zip(self._m("names"), self.equations(h, precision)):
                lines.append(f"  ({n})[k+{h}] = {eq}")
        if len(self.horizons) > 3:
            lines.append(f"  ... {len(self.horizons) - 3} more horizons (equations(h))")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"DirectForecaster(horizons={list(self.horizons)}, lags={self.lags}, "
                f"library={self.library!r}, optimizer={self.optimizer!r})")


# ------------------------------------------------------------------ context path
@dataclass(frozen=True)
class Latency:
    """Wall-clock seconds (time.perf_counter) of one context forecast."""
    fit: float          # identification on the context (0 with tune=True: the refit is in tune)
    tune: float         # validation-based selection including its refit (0 with tune=False)
    rollout: float

    @property
    def total(self) -> float:
        return self.fit + self.tune + self.rollout

    def as_dict(self) -> dict:
        return {"fit": self.fit, "tune": self.tune, "rollout": self.rollout, "total": self.total}


@dataclass(frozen=True)
class ContextForecast:
    """Forecast of one context: `horizon` samples after its last sample."""
    t: np.ndarray               # (H,) times after the context (absolute; step indices if discrete)
    states: np.ndarray          # (H, D); NaN after a failure
    status: RolloutStatus
    model: object               # the model identified on the context
    latency: Latency
    kind: str
    tuned: bool                 # tune=True was requested and selection ran
    fallback: bool              # frozen defaults were used although tuning was requested
    message: str                # why (empty if no fallback)
    selection: object = None    # selection report (tune=True), else None

    @property
    def ok(self) -> bool:
        return self.status.ok

    @property
    def x(self) -> np.ndarray:
        """The states (alias of `states`, as on Forecast)."""
        return self.states

    def __array__(self, dtype=None, copy=None):
        return _as_array(self.states, dtype, copy)

    @property
    def forecast(self) -> Forecast:
        return Forecast(self.t, self.states, self.status)


@dataclass(frozen=True)
class BatchContextForecast:
    """Forecasts of B independent contexts (each identified on its own context only)."""
    members: tuple

    def __len__(self) -> int:
        return len(self.members)

    def __getitem__(self, i) -> ContextForecast:
        return self.members[i]

    @property
    def t(self) -> np.ndarray:          # (B, H)
        return np.stack([m.t for m in self.members])

    @property
    def states(self) -> np.ndarray:     # (B, H, D)
        return np.stack([m.states for m in self.members])

    @property
    def x(self) -> np.ndarray:
        return self.states

    def __array__(self, dtype=None, copy=None):
        return _as_array(self.states, dtype, copy)

    @property
    def status(self) -> tuple:
        return tuple(m.status for m in self.members)

    @property
    def models(self) -> tuple:
        return tuple(m.model for m in self.members)

    @property
    def latency(self) -> tuple:
        return tuple(m.latency for m in self.members)

    @property
    def fallback(self) -> tuple:
        return tuple(m.fallback for m in self.members)

    @property
    def ok(self) -> bool:
        return all(m.ok for m in self.members)


def _tune(context, *, kind, dt, u, lags, library, optimizer, differentiation, fit_kw):
    """Context-internal validation-based selection: sindy.select.tune_context, which uses only
    the context (chronological split with purge) and returns (fitted model, selection report,
    fallback message: "" if selection ran, else why the fixed defaults were used)."""
    from . import select as _select
    return _select.tune_context(context, kind=kind, dt=dt, u=u, lags=lags, library=library,
                                optimizer=optimizer, differentiation=differentiation,
                                fit_kw=fit_kw)

def _context_step(n, dt, t, kind):
    """(step h or None, time of the last context sample)."""
    if kind == "discrete":
        if dt is not None or t is not None:
            raise ValueError('kind="discrete" takes no dt or t: time is the step index')
        return None, float(n - 1)
    if dt is None and t is None:
        raise ValueError(f'kind="{kind}" needs the sampling: pass dt= or t= (kind="discrete" '
                         "for maps)")
    if dt is not None and t is not None:
        raise ValueError("pass exactly one of dt or t")
    if dt is not None:
        h, _ = sample_times(n, dt=dt)
        return h, (n - 1) * h
    h, tt = sample_times(n, t=t)
    if h is None:
        raise ValueError("a context forecast counts its horizon in steps and needs a regular "
                         "grid, but t is irregular; fit with sindy.fit(context, t=t) and call "
                         "model.simulate(x0, target_times) instead")
    return h, float(tt[-1])


_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"


def _absolute_message(msg, t_last, scale):
    """A failure message of the model's own forecast in the context's absolute time (review
    M6 n-3): the model forecasts from the last context sample at time 0 (state: "t=0.5",
    maps: "step 273"), while t, t_last_valid and the forecast times are absolute. Times use 12
    significant digits (re-review n-13: with .6g a context ending near t = 100 printed "t=101"
    for 100.999)."""
    msg = re.sub(r"\bt(=| )" + _NUM, lambda m: f"t{m.group(1)}{float(m.group(2)) + t_last:.12g}",
                 msg)
    return re.sub(r"\bstep (\d+)\b", lambda m: f"step {m.group(1)} after the context end "
                  f"(t={t_last + scale * int(m.group(1)):.12g})", msg)


def _one_context(c, horizon, dt, t, u, u_future, kind, lags, tune, library, optimizer,
                 differentiation, fit_kw):
    h, t_last = _context_step(c.shape[0], dt, t, kind)
    if u is None and u_future is not None:
        raise ValueError("u_future given without context controls u")
    uf = None
    if u is not None:
        u = as_states(u, "u")
        if u.shape[0] != c.shape[0]:
            raise ValueError(f"u has {u.shape[0]} samples, the context {c.shape[0]}")
        if u_future is None:
            raise ValueError(f"the context has {u.shape[1]} control input(s); forecasting needs "
                             f"the known future controls u_future, shape ({horizon}, "
                             f"{u.shape[1]}), at the {horizon} forecast times")
        uf = as_states(u_future, "u_future")
        if uf.shape != (horizon, u.shape[1]):
            raise ValueError(f"u_future must have shape ({horizon}, {u.shape[1]}), got {uf.shape}")
    if kind != "state" and differentiation is not None:
        raise ValueError(f'differentiation applies to kind="state" only, not "{kind}"')
    if kind != "history" and lags is not None:
        raise ValueError('lags applies to kind="history" only')
    if "n_bootstrap" in fit_kw and not (tune and kind == "state"):
        raise ValueError('n_bootstrap applies to context tuning of kind="state" only (tune=True; '
                         'the stability refits of sindy.select.tune); kind="discrete"/"history" '
                         "tuning runs no stability refits and tune=False runs no selection")
    # tune=True with lags=None tunes the history length L over the hook's set (1, 2, 4, 8);
    # an explicit lags fixes L; tune=False uses DEFAULT_LAGS (review M6-R3)
    if not tune and lags is None:
        lags = DEFAULT_LAGS
    sel, fb, msg, fit_s, tune_s = None, False, "", 0.0, 0.0
    t0 = time.perf_counter()
    if tune:
        model, sel, msg = _tune(c, kind=kind, dt=h, u=u, lags=lags, library=library,
                                optimizer=optimizer, differentiation=differentiation,
                                fit_kw=fit_kw)
        fb = bool(msg)
        tune_s = time.perf_counter() - t0
    else:
        if kind == "state":
            model = SINDy(library, optimizer, differentiation).fit(c, dt=h, u=u, **fit_kw)
        elif kind == "discrete":
            model = DiscreteSINDy(library, optimizer).fit(c, u=u, **fit_kw)
        else:
            model = HistoryModel(lags, library, optimizer).fit(c, dt=h, u=u, **fit_kw)
        fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    if kind == "state":
        # forecast grid 0, h, ..., H·h from the last state; controls sampled on it
        cu = None if u is None else np.vstack([u[-1:], uf])
        out = model._rollout(c[-1], steps=horizon, u=cu)
    else:
        cu = None if u is None else np.vstack([u[-1:], uf[:-1]])
        out = model._rollout(c[-1], steps=horizon, u=cu) if kind == "discrete" else \
            model._rollout(c[-model.lags:], steps=horizon, u=cu)
    roll_s = time.perf_counter() - t0
    scale = 1.0 if h is None else h
    tf = t_last + scale * np.arange(1, horizon + 1, dtype=np.float64)
    s = out.status
    st = RolloutStatus(s.ok, s.message if s.ok else _absolute_message(s.message, t_last, scale),
                       float(tf[s.n_valid - 1]) if s.n_valid else t_last, s.n_valid, s.nfev)
    return ContextForecast(tf, out.states, st, model, Latency(fit_s, tune_s, roll_s), kind,
                           bool(tune) and not fb, fb, msg, sel)


def forecast(context, horizon: int, dt=None, t=None, *, u=None, u_future=None,
             kind: str = "state", lags: int | None = None, tune: bool = False, library=None,
             optimizer=None, differentiation=None, **fit_kw):
    """Context forecast (PR-10): identify a model on each context ONLY, then forecast `horizon`
    steps after its last sample.

        pred = sindy.forecasting.forecast(context, horizon=64, dt=0.01)   # context (T, D)
        pred.states, pred.t, pred.status, pred.latency, pred.model

    context: one context (T, D) -> ContextForecast; a list or (B, T, D) batch of independent
    contexts -> BatchContextForecast (one model per context, per-member status).
    dt or a regular t (shared, or one per context); kind="discrete" takes neither.
    kind: "state" (SINDy, integrated from the last state), "discrete" (DiscreteSINDy, iterated)
    or "history" (HistoryModel on the last `lags` samples; default lags=4 with tune=False;
    with tune=True, lags=None selects L from (1, 2, 4, 8) on the context and the report records
    it in selection.settings["lags_chosen"], while an explicit lags fixes L).
    u: context controls (T, n_u); u_future: the known controls at the `horizon` forecast times
    (horizon, n_u), required with u.
    tune=False (default) fits the frozen defaults (library, optimizer and differentiation as
    given, else Polynomial(2), STLSQ(), FiniteDifference()). tune=True uses context-internal
    validation (sindy.select; see _tune) and records a fallback to the frozen defaults when the
    context is too short for a reliable split.
    fit_kw: passed to the model's fit (e.g. feature_names). With kind="state" and tune=True
    they go to sindy.select.tune, so n_bootstrap= (default 8 stability refits per candidate;
    n_bootstrap=0 skips them: 122 instead of 1,090 fits for the default pool) applies there.
    Context tuning of maps (kind="discrete" or "history") runs no stability refits, and
    n_bootstrap is refused there and with tune=False (M6.5c).
    Latency (fit, tune, rollout) is measured per context with time.perf_counter."""
    horizon = _positive_int(horizon, "horizon")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    cs, multi = _trajectories(context, "context")
    n = len(cs)
    if t is not None and multi and isinstance(t, (list, tuple)):
        if len(t) != n:
            raise ValueError("pass one t per context")
        ts = list(t)
    else:
        ts = [t] * n
    if len({c.shape[1] for c in cs}) != 1:
        raise ValueError("all contexts must have the same number of variables")
    us = _per_trajectory(u, n, multi, "u")
    ufs = _per_trajectory(u_future, n, multi, "u_future")
    out = tuple(_one_context(c, horizon, dt, ts[i], us[i], ufs[i], kind, lags, tune, library,
                             optimizer, differentiation, fit_kw) for i, c in enumerate(cs))
    return BatchContextForecast(out) if multi else out[0]
