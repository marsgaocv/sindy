"""PDE data on rectilinear grids: grid metadata, spatial derivatives, the strong PDE library and
the model glue for field data (FEATURE_MATRIX DAT-09/10, DIF-08/10, PDE-01..04, PDE-06/07).

Layout (plan §6.2). One trajectory is a field `u` of shape (T, *space, D): time first, then one
axis per spatial dimension in the order of the `Grid`, channels last. A batch is (B, T, *space, D)
or a list of (T_i, *space, D) fields (time lengths may differ). Shape alone never decides that
data are spatial: fields are declared by passing `grid=` to `SINDy.fit` (a 3-D array without a
grid stays a batch of ODE trajectories, unchanged from M4). `to_canonical` reorders other
layouts, e.g. PySINDy's (X, T, D).

Spatial derivatives act along one spatial axis of a field:
  finite_difference  Fornberg weights (DIF-03 machinery). Non-periodic axes use the time-axis
                     stencil rules (centred interior, one-sided boundary; any spacing); periodic
                     axes use centred stencils wrapped around the period (DIF-08; uniform
                     spacing, even accuracy order).
  spectral           FFT derivative, periodic uniform axes only (DIF-10); refuses other axes.
Mixed derivatives are applied axis by axis.

Library terms. A `PDELibrary` combines a function library f(u) (any ODE library, applied
pointwise to the channels) with spatial derivatives ∂^α u_c. Columns, in PySINDy 2.1.0 order:
  [1] + f_j(u) + ∂^α u_c (α outer, channel inner) + f_j(u)·∂^α u_c (α, channel, then j)
Canonical terms: ("pde", f, d) with f a function-library term or None and d = (α, c) or None;
names use the axis names, e.g. "u", "u_x", "u_xx", "u_xy", "u u_x".
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from itertools import product
from typing import Sequence

import numpy as np

from . import libraries as _lib
from ._validate import UNIFORM_RTOL, unsupported
from .differentiation import finite_difference, fornberg_weights

AXIS_NAMES = ("x", "y", "z")
METHODS = ("finite_difference", "spectral")


# --------------------------------------------------------------------------- grid metadata
class Grid:
    """Rectilinear spatial grid: one strictly increasing coordinate array per spatial axis,
    a periodic flag per axis and axis names (DAT-09, PDE-06).

        Grid(x, periodic=True)                      1-D
        Grid(x, y, periodic=(True, False))          2-D, axes in field order (T, X, Y, D)
        Grid.uniform((256,), 16 / 256, periodic=True, origin=-8)

    A periodic axis must be uniformly spaced; its period is n·h (the point coords[0] + n·h is
    the image of coords[0], so it is not repeated in the data)."""

    def __init__(self, *coords, periodic=False, names=None):
        if len(coords) == 1 and isinstance(coords[0], (list, tuple)) and coords[0] and \
                np.ndim(coords[0][0]) == 1:
            coords = tuple(coords[0])
        if not coords:
            raise ValueError("a Grid needs at least one coordinate array")
        cs = []
        for k, c in enumerate(coords):
            a = np.array(c, dtype=np.float64)
            if a.ndim != 1:
                raise ValueError(f"grid axis {k}: coordinates must be 1-D (rectilinear grids "
                                 "only; curvilinear grids are not supported, PDE-06)")
            if a.size < 2 or not np.all(np.isfinite(a)) or np.any(np.diff(a) <= 0):
                raise ValueError(f"grid axis {k}: needs >= 2 finite, strictly increasing "
                                 "coordinates")
            a.setflags(write=False)
            cs.append(a)
        n = len(cs)
        per = (bool(periodic),) * n if np.ndim(periodic) == 0 else tuple(bool(p) for p in periodic)
        if len(per) != n:
            raise ValueError(f"periodic has {len(per)} entries for {n} spatial axes")
        if names is None:
            names = AXIS_NAMES[:n] if n <= 3 else tuple(f"x{k}" for k in range(n))
        names = tuple(str(s) for s in names)
        if len(names) != n or len(set(names)) != n or "t" in names:
            raise ValueError(f"axis names must be {n} distinct names other than 't', got {names}")
        self.coords, self.periodic, self.names = tuple(cs), per, names
        for k in range(n):
            if per[k] and self.spacing[k] is None:
                raise ValueError(f"grid axis {names[k]} is periodic but not uniformly spaced; "
                                 "periodic stencils and spectral derivatives need uniform spacing")

    @classmethod
    def uniform(cls, shape, spacing, periodic=False, origin=0.0, names=None) -> "Grid":
        shape = (int(shape),) if np.ndim(shape) == 0 else tuple(int(s) for s in shape)
        h = np.broadcast_to(np.asarray(spacing, dtype=np.float64), (len(shape),))
        o = np.broadcast_to(np.asarray(origin, dtype=np.float64), (len(shape),))
        return cls(*[o[k] + h[k] * np.arange(shape[k]) for k in range(len(shape))],
                   periodic=periodic, names=names)

    @property
    def ndim(self) -> int:
        return len(self.coords)

    @property
    def shape(self) -> tuple:
        return tuple(c.size for c in self.coords)

    @property
    def spacing(self) -> tuple:
        """Uniform step per axis (to UNIFORM_RTOL), or None for a non-uniform axis."""
        out = []
        for c in self.coords:
            h = (c[-1] - c[0]) / (c.size - 1)
            out.append(float(h) if np.max(np.abs(np.diff(c) - h)) <= UNIFORM_RTOL * h else None)
        return tuple(out)

    def period(self, axis: int) -> float:
        if not self.periodic[axis]:
            raise ValueError(f"axis {self.names[axis]} is not periodic")
        return self.spacing[axis] * self.coords[axis].size

    def axis_index(self, axis) -> int:
        if isinstance(axis, str):
            if axis not in self.names:
                raise ValueError(f"unknown axis {axis!r}; grid axes are {self.names}")
            return self.names.index(axis)
        if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)) or \
                not 0 <= axis < self.ndim:
            raise ValueError(f"spatial axis must be a name in {self.names} or 0..{self.ndim - 1}")
        return int(axis)

    def axis_weights(self, axis: int) -> np.ndarray:
        """Quadrature (cell) weights along one axis: h per point on a periodic axis, composite
        trapezoid otherwise."""
        c = self.coords[axis]
        if self.periodic[axis]:
            return np.full(c.size, self.spacing[axis])
        w = np.empty(c.size)
        d = np.diff(c)
        w[0], w[-1] = d[0] / 2, d[-1] / 2
        w[1:-1] = (d[:-1] + d[1:]) / 2
        return w

    def cell_weights(self) -> np.ndarray:
        """Spatial cell weights (*shape): tensor product of `axis_weights` (plan §8.4)."""
        w = np.ones(())
        for k in range(self.ndim):
            w = np.multiply.outer(w, self.axis_weights(k))
        return w

    def transpose(self, order) -> "Grid":
        order = [self.axis_index(a) for a in order]
        if sorted(order) != list(range(self.ndim)):
            raise ValueError("transpose needs a permutation of the grid axes")
        return Grid(*[self.coords[k] for k in order], periodic=[self.periodic[k] for k in order],
                    names=[self.names[k] for k in order])

    def __eq__(self, other) -> bool:
        return isinstance(other, Grid) and self.names == other.names and \
            self.periodic == other.periodic and self.shape == other.shape and \
            all(np.array_equal(a, b) for a, b in zip(self.coords, other.coords))

    def __hash__(self):
        return hash((self.names, self.periodic, self.shape))

    def __repr__(self) -> str:
        axes = ", ".join(f"{n}: {c.size} pts [{c[0]:g}, {c[-1]:g}]"
                         + (" periodic" if p else "")
                         for n, c, p in zip(self.names, self.coords, self.periodic))
        return f"Grid({axes})"

    def params(self) -> dict:
        return {"names": list(self.names), "periodic": list(self.periodic),
                "shape": list(self.shape), "spacing": list(self.spacing)}


def to_canonical(u, layout: str) -> np.ndarray:
    """Reorder an array to the canonical layout. `layout` names the axes of `u` with the letters
    b (batch), t (time), c (channels) and spatial axis letters (x, y, z, in grid order), e.g.
    "xtc" for PySINDy's (X, T, D) or "btyxc". Returns a view in (b, t, *space, c) order; missing
    b is fine, a missing c axis is added as a single channel."""
    lay = layout.replace(" ", "").replace(",", "")
    a = np.asarray(u)
    if len(set(lay)) != len(lay) or a.ndim != len(lay) or "t" not in lay:
        raise ValueError(f"layout {layout!r} must name each of the {a.ndim} axes of an array "
                         f"of shape {a.shape} once, including 't'")
    space = [ch for ch in AXIS_NAMES if ch in lay]
    bad = set(lay) - set("btc") - set(space)
    if bad or space != list(AXIS_NAMES[:len(space)]):
        raise ValueError(f"layout letters are b, t, c and x, y, z (in that order of use); got "
                         f"{layout!r}")
    target = [ch for ch in ["b", "t", *space, "c"] if ch in lay]
    out = np.transpose(a, [lay.index(ch) for ch in target])
    return out if "c" in lay else out[..., None]


# --------------------------------------------------------------------------- field validation
def as_field(x, grid: Grid, name: str = "x") -> np.ndarray:
    """A float64 (T, *grid.shape, D) field; actionable errors for ambiguous layouts."""
    a = np.asarray(x)
    if a.dtype == object or not (np.issubdtype(a.dtype, np.number) or a.dtype == bool):
        raise TypeError(f"{name}: expected a numeric array, got dtype {a.dtype}")
    if np.iscomplexobj(a):
        raise TypeError(f"{name}: complex data is not supported")
    want = 2 + grid.ndim
    hint = (f"fields are (T, {', '.join(grid.names)}, D) with grid shape {grid.shape}; "
            "reorder other layouts with sindy.pde.to_canonical (e.g. PySINDy's (X, T, D): "
            "to_canonical(u, 'xtc'))")
    if a.ndim == want - 1 and a.shape[1:] == grid.shape:
        raise ValueError(f"{name} has shape {a.shape}: missing the channel axis; pass "
                         f"{name}[..., None] for one channel ({hint})")
    if a.ndim != want:
        raise ValueError(f"{name} has {a.ndim} axes, a field on a {grid.ndim}-D grid has "
                         f"{want} ({hint})")
    if a.shape[1:-1] != grid.shape:
        swapped = a.shape[0] == grid.shape[0] if grid.ndim == 1 else False
        raise ValueError(f"{name} has spatial shape {a.shape[1:-1]} but the grid is "
                         f"{grid.shape}" + ("; the time and space axes look swapped" if swapped
                                             else "") + f" ({hint})")
    if a.shape[-1] == 0:
        raise ValueError(f"{name}: has zero channels")
    a = a.astype(np.float64, copy=False)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: contains non-finite values; missing data and partial fields "
                         "are not supported (FEATURE_MATRIX DAT-08)")
    return a


def as_fields(x, grid: Grid, name: str = "x"):
    """(list of (T_i, *space, D) fields, multi?) from one field, a batch or a list."""
    if not isinstance(grid, Grid):
        raise TypeError(f"grid must be a sindy.Grid, got {type(grid).__name__}")
    if isinstance(x, (list, tuple)):
        if not x or not all(isinstance(v, np.ndarray) for v in x):
            raise TypeError("a list/tuple is read as a list of fields and must contain arrays")
        fs = [as_field(v, grid, f"{name}[{i}]") for i, v in enumerate(x)]
        multi = True
    elif isinstance(x, np.ndarray) and x.ndim == grid.ndim + 3:
        fs, multi = [as_field(v, grid, f"{name}[{i}]") for i, v in enumerate(x)], True
    else:
        fs, multi = [as_field(x, grid, name)], False
    if len({f.shape[-1] for f in fs}) != 1:
        raise ValueError("all fields must have the same number of channels")
    return fs, multi


# --------------------------------------------------------------------------- spatial derivatives
def _check_method(method, order):
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}")


def derivative_along(f: np.ndarray, grid: Grid, axis, d: int = 1,
                     method: str = "finite_difference", order: int = 2,
                     array_axis: int | None = None) -> np.ndarray:
    """d-th derivative of array f along spatial grid axis `axis` (name or index). By default
    the spatial axes of f are at positions 1..ndim (a canonical field (T, *space[, D]));
    `array_axis` overrides the array position (e.g. 0 for f of shape (*space,))."""
    _check_method(method, order)
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 1:
        raise ValueError(f"d (derivative order) must be a positive integer, got {d!r}")
    k = grid.axis_index(axis)
    ax = 1 + k if array_axis is None else array_axis
    f = np.asarray(f, dtype=np.float64)
    n = grid.shape[k]
    if f.shape[ax] != n:
        raise ValueError(f"array axis {ax} has {f.shape[ax]} points, grid axis "
                         f"{grid.names[k]} has {n}")
    h = grid.spacing[k]
    if method == "spectral":
        if not grid.periodic[k]:
            raise ValueError(f"spectral derivatives need a periodic axis; axis {grid.names[k]} "
                             "is not periodic (use method='finite_difference')")
        wave = 2 * np.pi * np.fft.rfftfreq(n, d=h)
        mult = (1j * wave) ** d
        if d % 2 == 1 and n % 2 == 0:
            mult[-1] = 0.0                     # odd derivative of the Nyquist mode
        shape = [1] * f.ndim
        shape[ax] = mult.size
        return np.fft.irfft(np.fft.rfft(f, axis=ax) * mult.reshape(shape), n=n, axis=ax)
    if grid.periodic[k]:
        if order % 2:
            raise ValueError(f"periodic stencils are centred and reach even accuracy orders "
                             f"only; use order={order + 1}")
        m = (d + order - 1) // 2
        offs = np.arange(-m, m + 1)
        if offs.size > n:
            raise ValueError(f"a periodic stencil of {offs.size} points needs at least that "
                             f"many grid points, axis {grid.names[k]} has {n}")
        w = fornberg_weights(offs, d) / h ** d
        out = np.zeros_like(f)
        for o, wo in zip(offs, w):
            if wo != 0.0:
                out += wo * np.roll(f, -o, axis=ax)
        return out
    g = np.moveaxis(f, ax, 0)
    rest = g.shape[1:]
    flat = g.reshape(n, -1)
    kw = {"dt": h} if h is not None else {"t": grid.coords[k]}
    r = finite_difference(flat, order=order, d=d, boundary="one_sided", **kw)
    return np.moveaxis(r.reshape((n,) + rest), 0, ax)


def partial(f: np.ndarray, grid: Grid, alpha, method="finite_difference", order=2) -> np.ndarray:
    """∂^α f for a canonical field f (T, *space[, D]); alpha has one order per spatial axis."""
    alpha = _multiindex(alpha, grid.ndim)
    out = np.asarray(f, dtype=np.float64)
    for k, a in enumerate(alpha):
        if a:
            out = derivative_along(out, grid, k, a, method, order)
    return out


def _multiindex(alpha, ndim) -> tuple:
    a = (int(alpha),) if np.ndim(alpha) == 0 else tuple(alpha)
    if len(a) != ndim or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0
                             for v in a):
        raise ValueError(f"multi-index {alpha!r} must have {ndim} non-negative integer orders "
                         "(one per spatial axis)")
    return tuple(int(v) for v in a)


# --------------------------------------------------------------------------- strong library
@dataclass(frozen=True)
class PDELibrary:
    """Strong-form PDE library (PDE-01..04, PDE-06): f_j(u), ∂^α u_c and their products.

    function_library   ODE library applied pointwise to the channels (default
                       Polynomial(3, include_bias=False), as PySINDy).
    derivative_order   all multi-indices α with 1 <= |α| <= derivative_order, in
                       itertools.product order (PySINDy), unless `multiindices` is given.
    multiindices       custom derivative set: per-axis order tuples, e.g. [(2, 0), (0, 2)].
    include_bias       constant column first (PySINDy default False).
    include_interaction  products f_j(u)·∂^α u_c.
    method, order      spatial differentiation: "finite_difference" (accuracy `order`) or
                       "spectral" (periodic axes only)."""
    function_library: object = None
    derivative_order: int = 2
    include_bias: bool = False
    include_interaction: bool = True
    multiindices: tuple | None = None
    method: str = "finite_difference"
    order: int = 2

    def __post_init__(self):
        if self.function_library is None:
            object.__setattr__(self, "function_library", _lib.Polynomial(3, include_bias=False))
        if not isinstance(self.function_library, _lib.Library):
            raise TypeError("function_library must be a sindy library")
        if isinstance(self.derivative_order, bool) or \
                not isinstance(self.derivative_order, (int, np.integer)) or \
                self.derivative_order < 0:
            raise ValueError("derivative_order must be a non-negative integer")
        _check_method(self.method, self.order)
        if self.multiindices is not None:
            mi = tuple(tuple(int(v) for v in np.atleast_1d(a)) for a in self.multiindices)
            if not mi:
                raise ValueError("multiindices is empty; use derivative_order=0 for no "
                                 "derivative terms")
            if len({len(a) for a in mi}) != 1:
                raise ValueError("all multi-indices must have the same length (one order per "
                                 "spatial axis)")
            if any(min(a) < 0 for a in mi) or any(sum(a) == 0 for a in mi):
                raise ValueError("multi-indices must be non-negative and not all zero (the "
                                 "zero multi-index is the function library itself)")
            if len(set(mi)) != len(mi):
                raise ValueError(f"duplicate multi-indices in {mi}")
            object.__setattr__(self, "multiindices", mi)

    # ----------------------------------------------------------------- term planner
    def derivatives(self, ndim: int) -> list:
        if self.multiindices is not None:
            if len(self.multiindices[0]) != ndim:
                raise ValueError(f"multiindices have {len(self.multiindices[0])} entries, the "
                                 f"grid has {ndim} spatial axes")
            return list(self.multiindices)
        return [a for a in product(range(self.derivative_order + 1), repeat=ndim)
                if 0 < sum(a) <= self.derivative_order]

    def terms(self, d: int, ndim: int) -> list:
        fs = self.function_library.terms(d)
        ds = [(a, c) for a in self.derivatives(ndim) for c in range(d)]
        out = [("pde", None, None)] if self.include_bias else []
        out += [("pde", f, None) for f in fs] + [("pde", None, dc) for dc in ds]
        if self.include_interaction:
            out += [("pde", f, dc) for dc in ds for f in fs]
        return out

    def names(self, input_names: Sequence[str], axis_names: Sequence[str]) -> list[str]:
        fn = self.function_library.names(list(input_names))
        out = ["1"] if self.include_bias else []
        out += fn
        dn = [derivative_name(input_names[c], a, axis_names)
              for a in self.derivatives(len(axis_names)) for c in range(len(input_names))]
        out += dn
        if self.include_interaction:
            out += [f"{f} {g}" for g in dn for f in fn]
        return out

    # ----------------------------------------------------------------- evaluation
    def derivative_fields(self, u: np.ndarray, grid: Grid) -> dict:
        """{α: ∂^α u} for every α of the library (and the partial products needed)."""
        # the full order along one axis is applied at once (as PySINDy: FiniteDifference(d=α_k)),
        # axes in grid order; partial results are shared between multi-indices
        cache, out = {}, {}
        for a in self.derivatives(grid.ndim):
            f = u
            for k in range(grid.ndim):
                if a[k]:
                    key = a[:k + 1]
                    if key not in cache:
                        cache[key] = derivative_along(f, grid, k, a[k], self.method, self.order)
                    f = cache[key]
            out[a] = f
        return out

    def transform_field(self, u: np.ndarray, grid: Grid) -> np.ndarray:
        """Θ evaluated on one field: (T, *space, D) -> (T, *space, P)."""
        u = as_field(u, grid, "u")
        d = u.shape[-1]
        lead = u.shape[:-1]
        fv = self.function_library.transform(u.reshape(-1, d)).reshape(lead + (-1,))
        der = self.derivative_fields(u, grid)
        cols = [np.ones(lead + (1,))] if self.include_bias else []
        cols.append(fv)
        dstack = [der[a][..., c:c + 1] for a in self.derivatives(grid.ndim) for c in range(d)]
        if dstack:
            dv = np.concatenate(dstack, axis=-1)
            cols.append(dv)
            if self.include_interaction and fv.shape[-1]:
                cols.append((dv[..., :, None] * fv[..., None, :]).reshape(lead + (-1,)))
        return np.concatenate(cols, axis=-1)

    def params(self) -> dict:
        return {"type": "pde", "function_library": self.function_library.params(),
                "derivative_order": self.derivative_order, "include_bias": self.include_bias,
                "include_interaction": self.include_interaction,
                "multiindices": None if self.multiindices is None else
                [list(a) for a in self.multiindices], "method": self.method, "order": self.order}

    replace = replace


def derivative_name(channel: str, alpha, axis_names) -> str:
    return channel + "_" + "".join(n * a for n, a in zip(axis_names, alpha))


# --------------------------------------------------------------------------- model glue
def _is_pde_library(lib) -> bool:
    return hasattr(lib, "transform_field") or hasattr(lib, "weak_rows")


def fit_fields(model, x, *, dt, t, x_dot, grid, feature_names, time_unit, mode, weights,
               sample_weight, u, control_names):
    """SINDy.fit on field data (called when grid= is given)."""
    from . import model as _model
    from ._validate import names as _names
    if u is not None or control_names is not None:
        raise unsupported("PDE/CTL", "controls with PDE field data")
    if sample_weight is not None:
        raise unsupported("PDE/PR-31", "sample_weight with PDE field data")
    fields, multi = as_fields(x, grid)
    d = fields[0].shape[-1]
    names = _names(feature_names, d, default="u") if feature_names is not None or d > 1 \
        else ["u"]
    times = _model._times(fields, dt, t, multi)
    lib = model.library
    weak = hasattr(lib, "weak_rows")
    pointwise = not _is_pde_library(lib)
    if weak and x_dot is not None:
        raise ValueError("x_dot cannot be combined with a weak-form library: the weak target "
                         "-∫u ∂_t φ is formed from the field itself")
    xds = None
    if x_dot is not None:
        xds = [as_field(v, grid, "x_dot") for v in _model._per_trajectory(x_dot, len(fields),
                                                                           multi, "x_dot")]
        for f, v in zip(fields, xds):
            if v.shape != f.shape:
                raise ValueError(f"x_dot shape {v.shape} does not match x shape {f.shape}")
    thetas, targets, infos, dropped = [], [], [], 0
    smoothed = False
    for i, f in enumerate(fields):
        h = times[i]
        if weak:
            tt = h * np.arange(f.shape[0]) if np.ndim(h) == 0 else np.asarray(h)
            th, y, info = lib.weak_rows(f, tt, grid)
            infos.append(info)
            thetas.append(th)
            targets.append(y)
            continue
        if xds is None:
            fd, used = model.differentiation.apply(f.reshape(f.shape[0], -1), h)
            fd, used = fd.reshape(f.shape), used.reshape(f.shape)
            smoothed = bool(getattr(model.differentiation, "regress_on_smoothed", False))
        else:
            fd, used = xds[i], f
        th = lib.transform(used.reshape(-1, d)) if pointwise else \
            lib.transform_field(used, grid).reshape(-1, len(lib.terms(d, grid.ndim)))
        y = fd.reshape(-1, d)
        keep = np.all(np.isfinite(y), axis=1)
        dropped += int(np.sum(~keep))
        thetas.append(th[keep])
        targets.append(y[keep])
    if pointwise:
        terms, tnames = lib.terms(d), lib.names(names)
    else:
        terms, tnames = lib.terms(d, grid.ndim), lib.names(names, grid.names)
    hs = [h if np.ndim(h) == 0 else None for h in times]
    _ridge_check(model.optimizer, thetas, targets, tnames)
    model._fit_rows(thetas, targets, None, n_state=d, mode=mode, weights_mode=weights,
                    names=names, control_names=[], time=hs[0] if len(hs) == 1 else hs,
                    time_unit=time_unit, n_dropped=dropped, supplied=x_dot is not None,
                    smoothed=smoothed, irregular=[i for i, h in enumerate(hs) if h is None],
                    terms=terms, term_names=tnames)
    model._fit["grid"] = grid
    model._fit["field"] = {"form": "weak" if weak else "pointwise" if pointwise else "strong",
                           "weak": infos or None, "n_rows": [th.shape[0] for th in thetas]}
    return model


RIDGE_RATIO = 1e-2
CONTRIB_MIN = 1e-2


def _ridge_ratios(optimizer, thetas, targets=None):
    """alpha / ||θ_j||² per library column (None when no unscaled ridge applies). With targets,
    columns that contribute less than CONTRIB_MIN of the target norm in the unpenalized
    least-squares fit get ratio 0: shrinking a negligible column changes nothing."""
    alpha = getattr(optimizer, "alpha", None)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)) \
            or not alpha > 0 or getattr(optimizer, "normalize_columns", False) or \
            not hasattr(optimizer, "threshold"):
        return None
    sq = sum(np.einsum("ij,ij->j", th, th) for th in thetas)     # no n×P temporary (M8d perf)
    with np.errstate(divide="ignore"):
        r = np.where(sq > 0, float(alpha) / sq, 0.0)      # an all-zero column carries nothing
    penalized = getattr(optimizer, "sparse_ind", None)
    if penalized is not None:                 # unpenalized columns get no ridge (review m-2)
        idx = np.asarray(penalized, dtype=int).ravel()
        if idx.size and (idx.min() < -r.size or idx.max() >= r.size):
            return None                       # STLSQ reports the bad index itself (review N-1)
        mask = np.zeros(r.size, dtype=bool)
        mask[idx] = True
        r = np.where(mask, r, 0.0)
    if targets is not None and np.any(r > RIDGE_RATIO):   # the solve only when needed (m-1)
        th, y = np.vstack(thetas), np.vstack(targets)
        xi = np.linalg.lstsq(th, y, rcond=None)[0]
        contrib = np.abs(xi) * np.sqrt(sq)[:, None] / np.maximum(np.linalg.norm(y, axis=0),
                                                                 1e-300)
        r = np.where(np.max(contrib, axis=1) >= CONTRIB_MIN, r, 0.0)
    return r


def _ridge_check(optimizer, thetas, targets, tnames):
    """M8c U2 safeguard (result unchanged): STLSQ's ridge penalty alpha·||ξ||² is not scaled to
    the library columns. Weak-form columns are integrals over small windows, so the default
    alpha=0.05 can dominate them and return an empty or a wrong but plausible model. Warn when
    alpha exceeds RIDGE_RATIO·||θ_j||² for some column."""
    r = _ridge_ratios(optimizer, thetas, targets)
    if r is None:
        return
    big = [(float(v), n) for v, n in zip(r, tnames) if np.isfinite(v) and v > RIDGE_RATIO]
    if big:
        big.sort(reverse=True)
        shown = ", ".join(n for _, n in big[:4]) + (", ..." if len(big) > 4 else "")
        warnings.warn(f"PDE fit: the ridge penalty alpha={optimizer.alpha:g} is not small next "
                      f"to the scale of {len(big)} library column(s) ({shown}; alpha/||column||² "
                      f"up to {big[0][0]:.2g}): their coefficients are shrunk and true terms can "
                      "be dropped or replaced. Choose alpha relative to the column scale, e.g. "
                      "sindy.STLSQ(threshold=..., alpha=1e-5) (docs/pde.md)", UserWarning,
                      stacklevel=_user_level())


def _user_level():
    """warnings stacklevel of the first frame outside the sindy package (the user's call)."""
    import os
    import sys
    pkg, f, n = os.path.dirname(os.path.abspath(__file__)), sys._getframe(2), 2
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(pkg + os.sep):
        f, n = f.f_back, n + 1
    return n


def predict_fields(model, x, grid=None, trajectory=None):
    """Grid-shaped dx/dt (PDE-07): (T, *space, D) per field; a batch array gives a batch
    array, a list gives a list. Weak-form models are evaluated pointwise with the strong form
    of the same terms (`WeakPDELibrary.strong`)."""
    fitted = model._grid()
    grid = fitted if grid is None else grid
    if grid.ndim != fitted.ndim:
        raise ValueError(f"the model was fitted on a {fitted.ndim}-D grid, got {grid.ndim}-D")
    if grid.names != fitted.names:
        raise ValueError(f"grid axis names {grid.names} differ from the fitted {fitted.names}")
    fields, multi = as_fields(x, grid)
    d = model._get("n_state")
    if fields[0].shape[-1] != d:
        raise ValueError(f"model has {d} channels, got {fields[0].shape[-1]}")
    lib = model.library
    lib = getattr(lib, "strong", lib)
    pointwise = not _is_pde_library(lib)
    per = model._per_traj
    if multi and per and trajectory is None and len(fields) != model._get("coef").shape[0]:
        raise ValueError(f"got {len(fields)} fields for a model of "
                         f"{model._get('coef').shape[0]}; pass trajectory=")
    out = []
    for i, f in enumerate(fields):
        tr = i if (multi and per and trajectory is None) else trajectory
        coef = model._coef_for(tr)
        th = lib.transform(f.reshape(-1, d)).reshape(f.shape[:-1] + (-1,)) if pointwise else \
            lib.transform_field(f, grid)
        out.append(th @ coef)
    if not multi:
        return out[0]
    return np.stack(out) if isinstance(x, np.ndarray) else out


def score_fields(model, x, dt=None, t=None, x_dot=None, grid=None, trajectory=None) -> float:
    """Field-level derivative R², pooled over trajectories and grid points (targets from the
    model's time differentiation unless x_dot is given; weak models are scored pointwise)."""
    from . import model as _model
    g = model._grid() if grid is None else grid
    fields, multi = as_fields(x, g)
    if x_dot is None:
        times = _model._times(fields, dt, t, multi)
        pairs = [model.differentiation.apply(f.reshape(f.shape[0], -1), h)
                 for f, h in zip(fields, times)]
        xds = [p[0].reshape(f.shape) for p, f in zip(pairs, fields)]
        used = [p[1].reshape(f.shape) for p, f in zip(pairs, fields)]
    else:
        xds = [as_field(v, g, "x_dot") for v in _model._per_trajectory(x_dot, len(fields), multi,
                                                                         "x_dot")]
        used = fields
    ys, ps = [], []
    for i, (f, y) in enumerate(zip(used, xds)):
        tr = model._score_member(trajectory, i, len(fields), multi)
        p = predict_fields(model, f, g, tr)
        keep = np.all(np.isfinite(y), axis=-1)
        ys.append(y[keep])
        ps.append(p[keep])
    return _model.r2_score(np.vstack(ys), np.vstack(ps))


def simulate_field(model, u0, t=None, steps=None, *, method="RK45", rtol=1e-6, atol=1e-8,
                   max_abs=1e10, **solver_options):
    """Method-of-lines integration of a fitted PDE model (SINDy.simulate on a grid model).

    The right-hand side of the fitted model is evaluated on each snapshot with the library's
    spatial derivatives (a weak-form library uses its strong form, `WeakPDELibrary.strong`) and
    the flattened field is integrated with sindy.simulate.simulate (solve_ivp methods or "rk4",
    with the same divergence and failure status as ODE models). Every spatial axis must be
    periodic unless the library has no spatial derivatives: boundary conditions are not part of
    the fitted model. Returns a Forecast whose states are fields (T, *space, D)."""
    from .model import _uniform_step
    from .simulate import Forecast, simulate
    grid = model._grid()
    lib = getattr(model.library, "strong", model.library)
    pointwise = not _is_pde_library(lib)
    coef = model._get("coef")
    if coef.ndim == 3:
        raise ValueError(f"this model has one coefficient matrix per trajectory "
                         f"({coef.shape[0]}): simulate trajectory i with model[i].simulate(u0, t)")
    if not pointwise and lib.derivatives(grid.ndim) and not all(grid.periodic):
        bad = [n for n, p in zip(grid.names, grid.periodic) if not p]
        raise ValueError(f"simulating a PDE model needs periodic boundaries on every spatial "
                         f"axis, and axis {', '.join(bad)} of the fitted grid is not periodic: "
                         "the fitted equation does not say what happens at the boundary. "
                         "Integrate model(field) yourself with your boundary conditions "
                         "(docs/pde.md)")
    d = model._get("n_state")
    a = np.asarray(u0, dtype=np.float64)
    if d == 1 and a.shape == grid.shape:
        a = a[..., None]
    if a.shape != grid.shape + (d,):
        raise ValueError(f"u0 must be one initial field of shape {grid.shape + (d,)} "
                         f"(*space, channels) on the fitted grid, got {np.shape(u0)}")
    if (steps is None) == (t is None):
        raise ValueError("pass exactly one of t or steps")
    if steps is not None:
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        h = _uniform_step(model._get("dt"))
        if h is None:
            raise ValueError("the model was fitted on irregular or differing time steps; pass t=")
        t = h * np.arange(steps + 1)
    shape, n_terms = (1,) + grid.shape + (d,), coef.shape[0]

    def rhs(_t, v):
        if not np.all(np.isfinite(v)):          # diverged: let the integrator report it
            return np.full(v.size, np.nan)
        th = lib.transform(v.reshape(-1, d)) if pointwise else \
            lib.transform_field(v.reshape(shape), grid)
        return (th.reshape(-1, n_terms) @ coef).ravel()

    out = simulate(rhs, a.ravel(), t, method=method, rtol=rtol, atol=atol, max_abs=max_abs,
                   **solver_options)
    return Forecast(out.t, out.states.reshape((out.t.size,) + grid.shape + (d,)), out.status)
