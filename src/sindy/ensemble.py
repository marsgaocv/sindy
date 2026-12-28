"""Ensembles of sparse regressions (ENS-01..03; Fasel et al. 2022, Ensemble-SINDy).

`Ensemble(optimizer, ...)` is an optimizer: it fits `n_models` copies of `optimizer` on
resampled rows (bagging, ENS-01) and/or on libraries with `n_candidates_to_drop` randomly
dropped columns (library ensemble, ENS-02), re-embeds every model in the full (P, D) index and
aggregates them (median, mean or a callable, ENS-03). The base optimizer is used unchanged.

Resampling never crosses trajectory boundaries: rows are drawn **within each trajectory**
(stratified), with each trajectory contributing in proportion to its rows. Shared-mode fits
of several trajectories go through `fit_blocks`, which `SINDy.fit` calls with the
per-trajectory design matrices; `fit` treats its input as one block. Splits are made before
`fit` (the ensemble only sees the training rows it is given), so no resample mixes splits.

Randomness comes only from `seed` (CONTRACTS C6, PR-21): every call to fit / fit_blocks /
fit_group starts a fresh `np.random.default_rng(seed)`, so equal inputs give equal ensembles,
and in mode="independent" each trajectory is fitted exactly as a single-trajectory model
would be. seed=None draws fresh entropy, which is recorded in status.message.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import optimizers as _opt

AGGREGATORS = ("median", "mean")


@dataclass(frozen=True)
class EnsembleResult(_opt.Result):
    """Result of an ensemble fit: the aggregated coefficients plus every model."""
    coef_list: np.ndarray = None    # (n_models, P, D), physical units, dropped columns = 0
    inclusion: np.ndarray = None    # (P, D) fraction of models in which a coefficient is nonzero


@dataclass(frozen=True)
class Ensemble(_opt._Config):
    """Bagging and/or library ensemble around a sparse optimizer (ENS-01..03).

    optimizer:            the base optimizer (STLSQ, SR3, Lasso, ConstrainedSR3, ...).
    bagging:              resample rows, within each trajectory (ENS-01).
    n_subset:             rows per model (total over trajectories, allocated in proportion to
                          their rows); default: all rows with replacement (bootstrap), int(0.6·N)
                          without (as PySINDy). Without replacement n_subset <= rows.
    with_replacement:     sample rows with replacement (PySINDy: replace).
    library_ensemble:     drop `n_candidates_to_drop` library columns per model (ENS-02);
                          1 <= n_candidates_to_drop < P. Not combinable with base-optimizer
                          arrays indexed by column (initial_guess, weights, constraints,
                          sparse_ind).
    n_models:             number of models.
    aggregator:           "median" (default, PySINDy's default), "mean", or a callable mapping
                          the (n_models, P, D) coefficient array to a (P, D) array.
    seed:                 int seed for the generator; None draws fresh entropy (recorded).
    The fitted support is aggregated coefficient != 0; `EnsembleResult.inclusion` gives the
    inclusion probabilities and `coef_list` every model."""
    optimizer: object = None
    bagging: bool = True
    library_ensemble: bool = False
    n_models: int = 20
    n_subset: int | None = None
    with_replacement: bool = True
    n_candidates_to_drop: int = 1
    aggregator: str | Callable = field(default="median", compare=False)
    seed: int | None = None

    def __post_init__(self):
        if self.optimizer is None or not hasattr(self.optimizer, "fit"):
            raise ValueError("Ensemble needs a base optimizer with a fit method")
        if isinstance(self.optimizer, Ensemble):
            raise ValueError("an Ensemble cannot wrap another Ensemble")
        if not (self.bagging or self.library_ensemble):
            raise ValueError("Ensemble needs bagging=True and/or library_ensemble=True; "
                             "otherwise use the base optimizer directly (ENS-01)")
        for name in ("n_models", "n_candidates_to_drop"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
                raise ValueError(f"{name} must be a positive integer, got {v!r}")
        if self.n_subset is not None and (isinstance(self.n_subset, bool) or not isinstance(
                self.n_subset, (int, np.integer)) or self.n_subset < 1):
            raise ValueError(f"n_subset must be a positive integer or None, got "
                             f"{self.n_subset!r}")
        if not (callable(self.aggregator) or self.aggregator in AGGREGATORS):
            raise ValueError(f"aggregator must be one of {AGGREGATORS} or a callable, got "
                             f"{self.aggregator!r}")
        if self.seed is not None and (isinstance(self.seed, bool)
                                      or not isinstance(self.seed, (int, np.integer))):
            raise ValueError(f"seed must be an int or None, got {self.seed!r}")

    # ------------------------------------------------------------------ public fits
    def fit(self, theta, y, sample_weight=None) -> EnsembleResult:
        """One block of rows (one trajectory)."""
        return self.fit_blocks([theta], [y], None if sample_weight is None else [sample_weight])

    def fit_blocks(self, thetas, ys, sample_weights=None) -> EnsembleResult:
        """One shared model on several trajectories (blocks of rows); bags are drawn within
        each block, then stacked."""
        blocks, rng, seed = self._setup(thetas, ys, sample_weights)
        p, d = blocks[0][0].shape[1], blocks[0][1].shape[1]
        coefs, stats = [], []
        for rows, cols in self._draws(blocks, rng, p):
            th = np.vstack([b[0][r][:, cols] for b, r in zip(blocks, rows)])
            yy = np.vstack([b[1][r] for b, r in zip(blocks, rows)])
            sw = None if blocks[0][2] is None else np.concatenate(
                [b[2][r] for b, r in zip(blocks, rows)])
            res = self.optimizer.fit(th, yy) if sw is None else \
                self.optimizer.fit(th, yy, sample_weight=sw)
            coefs.append(self._embed(res.coef, cols, p, d))
            stats.append(res.status)
        theta = np.vstack([_opt._check_inputs(b[0], b[1], b[2])[0] for b in blocks])
        return self._result(np.array(coefs), stats, theta, seed, None)

    def fit_group(self, thetas, ys, sample_weights=None):
        """mode="shared_support": every model is a group fit of the base optimizer on bags
        drawn within each trajectory, with the same dropped columns for all trajectories.
        Aggregation is per trajectory; the common support is the union over trajectories of
        the aggregated nonzeros (members whose own aggregate is zero are listed in
        info["weak_members"] with their fraction). Returns (list of B results, info)."""
        if not hasattr(self.optimizer, "fit_group"):
            raise NotImplementedError(
                f'mode="shared_support" needs a group-sparse base optimizer and '
                f"{type(self.optimizer).__name__} has none (STLSQ provides a group threshold; "
                "FEATURE_MATRIX PR-02).")
        blocks, rng, seed = self._setup(thetas, ys, sample_weights)
        p, d = blocks[0][0].shape[1], blocks[0][1].shape[1]
        coefs, stats = [], []                                        # coefs (M, B, P, D)
        for rows, cols in self._draws(blocks, rng, p):
            res, _ = self.optimizer.fit_group(
                [b[0][r][:, cols] for b, r in zip(blocks, rows)], [b[1][r] for b, r in
                                                                   zip(blocks, rows)],
                None if blocks[0][2] is None else [b[2][r] for b, r in zip(blocks, rows)])
            coefs.append([self._embed(q.coef, cols, p, d) for q in res])
            stats.extend(q.status for q in res)
        coefs = np.array(coefs)
        aggs = [self._aggregate(coefs[:, k]) for k in range(len(blocks))]
        common = np.logical_or.reduce([a != 0 for a in aggs])
        out = [self._result(coefs[:, k], stats, _opt._check_inputs(*blocks[k])[0], seed, common)
               for k in range(len(blocks))]
        frac = np.mean([a == 0 for a in aggs], axis=0)
        info = {"support": common.copy(),
                "weak_members": tuple((int(i), int(j), float(frac[i, j]))
                                      for i, j in np.argwhere(common & (frac > 0)))}
        return out, info

    # ------------------------------------------------------------------ internals
    def _setup(self, thetas, ys, sample_weights):
        if not len(thetas) or len(thetas) != len(ys):
            raise ValueError("Ensemble needs equally many (>= 1) design matrices and targets")
        sws = [None] * len(thetas) if sample_weights is None else list(sample_weights)
        if len(sws) != len(thetas) or (any(w is None for w in sws) and
                                        not all(w is None for w in sws)):
            raise ValueError("sample weights must be given for every block or for none")
        blocks = []
        for th, y, w in zip(thetas, ys, sws):
            _opt._check_inputs(th, y, w)                       # validation only
            th, y = np.asarray(th, dtype=np.float64), np.asarray(y, dtype=np.float64)
            blocks.append((th, y if y.ndim == 2 else y[:, None],
                           None if w is None else np.asarray(w, dtype=np.float64)))
        if len({(b[0].shape[1], b[1].shape[1]) for b in blocks}) != 1:
            raise ValueError("all blocks must have the same terms and targets")
        p = blocks[0][0].shape[1]
        if self.library_ensemble:
            if not self.n_candidates_to_drop < p:
                raise ValueError(f"n_candidates_to_drop={self.n_candidates_to_drop} must be "
                                 f"smaller than the number of library columns ({p}) (ENS-02)")
            held = [k for k in ("initial_guess", "weights", "constraint_lhs", "sparse_ind")
                    if getattr(self.optimizer, k, None) is not None]
            if held:
                raise ValueError(f"library_ensemble=True drops library columns, but the base "
                                 f"optimizer holds per-column settings {held}; unsupported "
                                 "combination (docs/guide/variants.md)")
        seed = self.seed if self.seed is not None else int(np.random.SeedSequence().entropy)
        return blocks, np.random.default_rng(seed), seed

    def _counts(self, sizes):
        """Rows drawn from each block: proportional allocation (largest remainder)."""
        n = sum(sizes)
        total = self.n_subset if self.n_subset is not None else \
            (n if self.with_replacement else int(0.6 * n))
        if not self.with_replacement and total > n:
            raise ValueError(f"n_subset={total} exceeds the {n} available rows without "
                             "replacement; lower n_subset or set with_replacement=True (ENS-01)")
        if total < len(sizes):
            raise ValueError(f"n_subset={total} is smaller than the number of trajectories "
                             f"({len(sizes)}); every trajectory needs at least one row")
        exact = np.array(sizes, dtype=np.float64) * total / n
        k = np.floor(exact).astype(int)
        k[np.argsort(-(exact - k), kind="stable")[:total - k.sum()]] += 1
        k = np.maximum(k, 1)
        if not self.with_replacement:
            k = np.minimum(k, sizes)
        return k

    def _draws(self, blocks, rng, p):
        """(row indices per block, kept columns) for each model; one generator, fixed order:
        per model, the bag of each block in order, then the dropped columns."""
        sizes = [b[0].shape[0] for b in blocks]
        counts = self._counts(sizes) if self.bagging else None
        for _ in range(self.n_models):
            rows = [rng.choice(n, k, replace=self.with_replacement)
                    for n, k in zip(sizes, counts)] if self.bagging else \
                [np.arange(n) for n in sizes]
            cols = np.sort(rng.choice(p, p - self.n_candidates_to_drop, replace=False)) \
                if self.library_ensemble else np.arange(p)
            yield rows, cols

    @staticmethod
    def _embed(coef, cols, p, d):
        full = np.zeros((p, d))
        full[cols] = coef
        return full

    def _aggregate(self, coefs):
        if self.aggregator == "median":
            return np.median(coefs, axis=0)
        if self.aggregator == "mean":
            return np.mean(coefs, axis=0)
        out = np.asarray(self.aggregator(coefs.copy()), dtype=np.float64)
        if out.shape != coefs.shape[1:]:
            raise ValueError(f"the aggregator returned shape {out.shape}; expected "
                             f"{coefs.shape[1:]} (P, D)")
        return out

    def _result(self, coefs, stats, theta, seed, common):
        coef = self._aggregate(coefs)
        support = coef != 0 if common is None else common
        n_ok = sum(s.ok for s in stats)
        state = "converged" if n_ok == len(stats) else \
            ("failed" if any(s.state == "failed" for s in stats) else "max_iter")
        what = ", ".join(filter(None, [
            f"bagging (n_subset={self.n_subset or 'default'}, "
            f"with_replacement={self.with_replacement}, "
            "within trajectories)" if self.bagging else "",
            f"library ensemble (drop {self.n_candidates_to_drop})" if self.library_ensemble
            else ""]))
        agg = self.aggregator if isinstance(self.aggregator, str) else "callable"
        msg = (f"ensemble of {self.n_models} {type(self.optimizer).__name__} models: {what}; "
               f"{agg} aggregate; seed={seed}; {n_ok}/{len(stats)} member fits converged")
        res = None
        if isinstance(self.optimizer, _opt.ConstrainedSR3):
            res = self.optimizer._residual(coef)      # M5-R4: report the aggregate's residual
            if self.optimizer._violated(coef):
                import warnings
                msg += f"; the {agg} aggregate violates the constraints (max residual {res:.3g})"
                hint = ("linear constraints are preserved by aggregator='mean', not by the "
                        "median" if self.optimizer.project_output else
                        "the members use project_output=False and do not satisfy the "
                        "constraints themselves; use project_output=True (and "
                        "aggregator='mean') for constrained coefficients")
                warnings.warn(f"the {agg} of constrained ensemble members violates the equality "
                              f"constraints (max |C·vec(Ξ) - d| = {res:.3g}); {hint}",
                              UserWarning, stacklevel=4)
        rank, ncol, cond = _opt._support_conditioning(theta, support)
        status = _opt.SolverStatus(state, max(s.iterations for s in stats), msg, tuple(rank),
                                   tuple(ncol), tuple(cond), constraint_residual=res)
        return EnsembleResult(coef, support, status, coefs, np.mean(coefs != 0, axis=0))

    def params(self) -> dict:
        agg = self.aggregator if isinstance(self.aggregator, str) else "callable"
        return {"type": "ensemble", "optimizer": self.optimizer.params(),
                "bagging": self.bagging, "library_ensemble": self.library_ensemble,
                "n_models": self.n_models, "n_subset": self.n_subset,
                "with_replacement": self.with_replacement,
                "n_candidates_to_drop": self.n_candidates_to_drop, "aggregator": agg,
                "seed": self.seed}

    @classmethod
    def from_params(cls, p: dict) -> "Ensemble":
        p = dict(p)
        if p.get("aggregator") == "callable":
            raise ValueError("this Ensemble used a custom aggregator callable, which cannot be "
                             "restored from JSON; rebuild the optimizer in code")
        return cls(optimizer=_opt.from_params(p.pop("optimizer")), **p)
