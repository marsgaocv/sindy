"""Forecasting baselines (plan §7.1, M6a): Persistence and LinearAR.

Both share the interface of HistoryModel: `fit(y, dt=None, t=None)` on one trajectory, a list or
a (B, T, D) batch (windows within trajectories, regular grids only), and
`forecast(window, steps)` from the last `lags` observations in time order, returning future
samples only as a Forecast or BatchForecast with per-member RolloutStatus.
"""
from __future__ import annotations

import numpy as np

from .forecasting import _DelayForecaster, _positive_int, delay_windows
from .model import NotFittedError


class Persistence(_DelayForecaster):
    """Last value carried forward: y_{k+j} = y_k for every j."""
    lags = 1

    def fit(self, y, dt=None, t=None, *, feature_names=None) -> "Persistence":
        self._prepare(y, dt, t, None, feature_names)
        return self

    def forecast(self, window, steps: int, *, max_abs: float = 1e10):
        d = self._m("n_obs")
        return self._iterate_windows(window, steps, None, lambda z: z[:, :d], max_abs)

    def summary(self, precision: int = 3) -> str:
        return "\n".join(self._base_summary("Persistence baseline (y[k+j] = y[k])", None))

    def __repr__(self) -> str:
        return "Persistence()"


class LinearAR(_DelayForecaster):
    """Linear autoregression of order L on the delay window,

        y_{k+1} = c + A_1 y_k + A_2 y_{k-1} + ... + A_L y_{k-L+1},

    fitted by ridge least squares (alpha >= 0, intercept not penalized) on windows built within
    each trajectory. The solve uses an SVD least-squares on the augmented system
    [Z; sqrt(alpha) I] W = [Y; 0] (no normal equations), so it is rank safe."""

    def __init__(self, order: int, alpha: float = 0.0, intercept: bool = True):
        super().__init__()
        self.lags = _positive_int(order, "order")
        if not (np.isfinite(alpha) and alpha >= 0):
            raise ValueError(f"alpha must be a non-negative finite number, got {alpha!r}")
        self.alpha, self.intercept = float(alpha), bool(intercept)
        self._coef = None

    @property
    def order(self) -> int:
        return self.lags

    def fit(self, y, dt=None, t=None, *, feature_names=None) -> "LinearAR":
        ys, _, _, _, names, _ = self._prepare(y, dt, t, None, feature_names)
        z, tg = [], []
        for i, yi in enumerate(ys):
            zi, ti, _ = delay_windows(yi, self.lags)
            if zi.shape[0] == 0:
                raise ValueError(f"trajectory {i} has {yi.shape[0]} samples; order={self.lags} "
                                 f"needs at least {self.lags + 1}")
            z.append(zi)
            tg.append(ti)
        a, b = self._design(np.vstack(z)), np.vstack(tg)
        n_pen = self.lags * len(names)
        if self.alpha > 0:
            pen = np.zeros((n_pen, a.shape[1]))
            pen[:, a.shape[1] - n_pen:] = np.sqrt(self.alpha) * np.eye(n_pen)
            a, b = np.vstack([a, pen]), np.vstack([b, np.zeros((n_pen, b.shape[1]))])
        coef, _, rank, sv = np.linalg.lstsq(a, b, rcond=None)
        self._coef = coef
        self._meta.update(rank=int(rank), n_columns=a.shape[1], n_windows=sum(len(v) for v in tg),
                          cond=float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else float("inf"))
        return self

    def _design(self, z):
        return np.hstack([np.ones((z.shape[0], 1)), z]) if self.intercept else z

    def _fitted(self):
        if self._coef is None:
            raise NotFittedError("this LinearAR is not fitted yet; call fit() first")
        return self._coef

    def coefficients(self) -> np.ndarray:
        """W (P, D): rows follow term_names ('1' first if intercept, then y0[k], ..., lags)."""
        return self._fitted().copy()

    @property
    def term_names(self) -> list[str]:
        self._fitted()
        return (["1"] if self.intercept else []) + self.delay_names()

    def forecast(self, window, steps: int, *, max_abs: float = 1e10):
        w = self._fitted()
        return self._iterate_windows(window, steps, None, lambda z: self._design(z) @ w, max_abs)

    def summary(self, precision: int = 3) -> str:
        lines = self._base_summary(f"LinearAR baseline (order {self.lags}, ridge alpha="
                                   f"{self.alpha}, intercept={self.intercept})", None)
        lines.append(f"fit: {self._m('n_windows')} windows, rank {self._m('rank')} of "
                     f"{self._m('n_columns')} columns, cond {self._m('cond'):.3g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"LinearAR(order={self.lags}, alpha={self.alpha}, intercept={self.intercept})"
