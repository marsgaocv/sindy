"""Candidate-function libraries.

A library maps states X (N, D) to a design matrix Θ (N, P). Every library provides
  terms(D)              canonical machine form of each column (CONTRACTS C2)
  names(input_names)    display names, derived from the same term list as the columns
  transform(X, cols)    Θ, or only the listed columns (used for sparse rollout, PR-14)
Canonical terms: a polynomial term is a tuple of exponents (one per state variable);
Fourier terms are ("sin"|"cos", k, i); custom terms are ("custom", function_index, inputs);
terms of a callable library are ("callable", j).
Libraries combine with `+` (column concatenation, LIB-03) and `*` (row-wise tensor product,
LIB-04: every pair of columns multiplied, first factor outermost), and `lib.on(inputs)` restricts
a library to a subset of the input columns (inputs are the state columns followed by the control
columns). Tensor terms are ("tensor", t1, t2, ...); subset terms are ("on", inputs, t).
Display-name formats follow PySINDy 2.1.0 (LIB-16), so equations read the same in both packages.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, field, replace
from itertools import combinations, combinations_with_replacement, product
from math import comb
from typing import Callable, Sequence

import numpy as np

from . import _tunable
from ._validate import as_states


class Library:
    """Shared behaviour; concrete libraries implement terms, names and transform."""

    def __add__(self, other: "Library") -> "Concat":
        if not isinstance(other, Library):
            return NotImplemented
        left = self.libraries if isinstance(self, Concat) else (self,)
        right = other.libraries if isinstance(other, Concat) else (other,)
        return Concat(tuple(left) + tuple(right))

    def __mul__(self, other: "Library") -> "Tensor":
        if not isinstance(other, Library):
            return NotImplemented
        left = self.libraries if isinstance(self, Tensor) else (self,)
        right = other.libraries if isinstance(other, Tensor) else (other,)
        return Tensor(tuple(left) + tuple(right))

    def on(self, inputs) -> "Subset":
        """This library evaluated on the listed input columns only (LIB-04/LIB-05 inputs)."""
        return Subset(self, tuple(int(i) for i in inputs))

    def n_terms(self, d: int) -> int:
        return len(self.terms(d))

    replace = replace


def _cols(n_terms: int, columns):
    if columns is None:
        return np.arange(n_terms)
    c = np.asarray(columns, dtype=int)
    if c.size and (c.min() < 0 or c.max() >= n_terms):
        raise IndexError("library column index out of range")
    return c


# --------------------------------------------------------------------------- polynomial
def poly_exponents(d: int, degree: int, include_bias: bool = True,
                   interaction_only: bool = False, include_interaction: bool = True) -> np.ndarray:
    """Exponent matrix (P, d) in PySINDy / scikit-learn order (graded lexicographic)."""
    blocks = [np.zeros((int(include_bias), d), dtype=int)]
    if not include_interaction:
        blocks += [e * np.eye(d, dtype=int) for e in range(1, degree + 1)]
    else:
        it = combinations if interaction_only else combinations_with_replacement
        for deg in range(1, degree + 1):
            c = np.array(list(it(range(d), deg)), dtype=int).reshape(-1, deg)
            flat = (np.arange(len(c))[:, None] * d + c).ravel()  # variable counts per row
            blocks.append(np.bincount(flat, minlength=len(c) * d).reshape(len(c), d))
    return np.concatenate(blocks)


def n_poly_terms(d: int, degree: int, include_bias: bool = True,
                 interaction_only: bool = False, include_interaction: bool = True) -> int:
    """Number of polynomial terms without building them (LIB-12)."""
    if not include_interaction:
        return int(include_bias) + d * degree
    if interaction_only:
        return sum(comb(d, k) for k in range(0 if include_bias else 1, min(degree, d) + 1))
    return comb(d + degree, degree) - (0 if include_bias else 1)


@dataclass(frozen=True)
class Polynomial(Library):
    """All monomials up to `degree` (LIB-07, LIB-08)."""
    degree: int = 2
    include_bias: bool = True
    interaction_only: bool = False
    include_interaction: bool = True

    def __post_init__(self):
        _tunable.check(self, "degree", _tunable.nonneg_int, "a non-negative integer")
        if self.interaction_only and not self.include_interaction:
            raise ValueError("interaction_only=True requires include_interaction=True")
        if self.degree in (0, (0,)) and not self.include_bias:
            raise ValueError("degree=0 without include_bias gives an empty library")

    def exponents(self, d: int) -> np.ndarray:
        _tunable.refuse(self, "degree")
        return poly_exponents(d, self.degree, self.include_bias, self.interaction_only,
                              self.include_interaction)

    def terms(self, d: int) -> list:
        return [tuple(int(v) for v in r) for r in self.exponents(d)]

    def n_terms(self, d: int) -> int:
        _tunable.refuse(self, "degree")
        return n_poly_terms(d, self.degree, self.include_bias, self.interaction_only,
                            self.include_interaction)

    def names(self, input_names: Sequence[str]) -> list[str]:
        return [poly_name(r, input_names) for r in self.exponents(len(input_names))]

    def transform(self, x, columns=None) -> np.ndarray:
        x = as_states(x)
        return eval_monomials(x, self.exponents(x.shape[1])[_cols(self.n_terms(x.shape[1]), columns)])

    def params(self) -> dict:
        return {"type": "polynomial", "degree": self.degree, "include_bias": self.include_bias,
                "interaction_only": self.interaction_only,
                "include_interaction": self.include_interaction}


def poly_name(exps, input_names) -> str:
    parts = [n if e == 1 else f"{n}^{e}" for n, e in zip(input_names, exps) if e]
    return " ".join(parts) if parts else "1"


def eval_monomials(x: np.ndarray, exps: np.ndarray) -> np.ndarray:
    """Columns prod_j x[:, j]**exps[k, j], with powers built by repeated multiplication and
    factors multiplied in increasing j. Powers are kept as contiguous rows (D, N)."""
    n, d = x.shape
    out = np.empty((n, exps.shape[0]))
    if exps.shape[0] == 0:
        return out
    top = int(exps.max(initial=0))
    pw = [None, np.ascontiguousarray(x.T)]
    for _ in range(2, top + 1):
        pw.append(pw[-1] * pw[1])
    for k, row in enumerate(exps.tolist()):
        f = [pw[e][j] for j, e in enumerate(row) if e]
        col = out[:, k]
        if len(f) < 2:
            col[...] = f[0] if f else 1.0
            continue
        np.multiply(f[0], f[1], out=col)
        for v in f[2:]:
            col *= v
    return out


# --------------------------------------------------------------------------- Fourier
@dataclass(frozen=True)
class Fourier(Library):
    """sin(k x_i), cos(k x_i) for k = 1..n_frequencies, ordered (k, i, sin/cos) as PySINDy (LIB-14)."""
    n_frequencies: int = 1
    include_sin: bool = True
    include_cos: bool = True

    def __post_init__(self):
        if isinstance(self.n_frequencies, bool) or not isinstance(self.n_frequencies, (int, np.integer)) \
                or self.n_frequencies < 1:
            raise ValueError("n_frequencies must be a positive integer")
        if not (self.include_sin or self.include_cos):
            raise ValueError("include_sin and include_cos cannot both be False")

    def terms(self, d: int) -> list:
        out = []
        for k in range(1, self.n_frequencies + 1):
            for i in range(d):
                if self.include_sin:
                    out.append(("sin", k, i))
                if self.include_cos:
                    out.append(("cos", k, i))
        return out

    def names(self, input_names) -> list[str]:
        return [f"{f}({k} {input_names[i]})" for f, k, i in self.terms(len(input_names))]

    def transform(self, x, columns=None) -> np.ndarray:
        x = as_states(x)
        terms = self.terms(x.shape[1])
        sel = [terms[c] for c in _cols(len(terms), columns)]
        out = np.empty((x.shape[0], len(sel)))
        for j, (f, k, i) in enumerate(sel):
            out[:, j] = (np.sin if f == "sin" else np.cos)(k * x[:, i])
        return out

    def params(self) -> dict:
        return {"type": "fourier", "n_frequencies": self.n_frequencies,
                "include_sin": self.include_sin, "include_cos": self.include_cos}


# --------------------------------------------------------------------------- custom
def arity(f: Callable) -> int:
    """Number of required positional arguments (defaults do not count; ufuncs use nin)."""
    if isinstance(f, np.ufunc):
        return f.nin
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"cannot determine the arity of {f!r}; pass arities=") from exc
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return sum(p.kind in kinds and p.default is inspect.Parameter.empty
               for p in sig.parameters.values())


@dataclass(frozen=True)
class Custom(Library):
    """User functions applied to combinations of state variables (LIB-15).

    functions: callables of k array arguments returning an array.
    names:     optional callables mapping k input names to a display name, or format strings
               with k `{}` placeholders. Default "f<j>(x0,x1)".
    arities:   optional explicit argument counts (otherwise inferred, defaults excluded).
    interaction_only: combinations without repetition (True, PySINDy default) or with."""
    functions: tuple = ()
    names_: tuple | None = field(default=None)
    interaction_only: bool = True
    include_bias: bool = False
    arities: tuple | None = None

    def __init__(self, functions, names=None, interaction_only=True, include_bias=False,
                 arities=None):
        functions = tuple(functions)
        if not functions:
            raise ValueError("Custom needs at least one function")
        if names is not None and len(names) != len(functions):
            raise ValueError("functions and names must have the same length")
        ar = tuple(arities) if arities is not None else tuple(arity(f) for f in functions)
        if len(ar) != len(functions) or any(a < 1 for a in ar):
            raise ValueError(f"invalid arities {ar}")
        object.__setattr__(self, "functions", functions)
        object.__setattr__(self, "names_", None if names is None else tuple(names))
        object.__setattr__(self, "interaction_only", bool(interaction_only))
        object.__setattr__(self, "include_bias", bool(include_bias))
        object.__setattr__(self, "arities", ar)

    def replace(self, **changes) -> "Custom":
        kw = dict(functions=self.functions, names=self.names_, interaction_only=self.interaction_only,
                  include_bias=self.include_bias, arities=self.arities)
        if "functions" in changes and "arities" not in changes:
            kw["arities"] = None
        kw.update(changes)
        return Custom(**kw)

    def terms(self, d: int) -> list:
        it = combinations if self.interaction_only else combinations_with_replacement
        out = [(0,) * d] if self.include_bias else []
        for j, a in enumerate(self.arities):
            out += [("custom", j, c) for c in it(range(d), a)]
        return out

    def names(self, input_names) -> list[str]:
        out = []
        for t in self.terms(len(input_names)):
            if not isinstance(t[0], str):
                out.append("1")
                continue
            _, j, c = t
            args = [input_names[i] for i in c]
            if self.names_ is None:
                out.append(f"f{j}(" + ",".join(args) + ")")
            elif isinstance(self.names_[j], str):
                out.append(self.names_[j].format(*args))
            else:
                out.append(str(self.names_[j](*args)))
        return out

    def transform(self, x, columns=None) -> np.ndarray:
        x = as_states(x)
        terms = self.terms(x.shape[1])
        sel = [terms[c] for c in _cols(len(terms), columns)]
        out = np.empty((x.shape[0], len(sel)))
        for k, t in enumerate(sel):
            if not isinstance(t[0], str):
                out[:, k] = 1.0
                continue
            _, j, c = t
            v = np.asarray(self.functions[j](*[x[:, i] for i in c]), dtype=np.float64)
            out[:, k] = np.broadcast_to(v, (x.shape[0],))
        return out

    def params(self) -> dict:
        return {"type": "custom", "n_functions": len(self.functions),
                "interaction_only": self.interaction_only, "include_bias": self.include_bias,
                "arities": list(self.arities)}


# --------------------------------------------------------------------------- callable
@dataclass(frozen=True)
class FunctionLibrary(Library):
    """A plain callable `f(X) -> Θ` with fixed column names (CONTRACTS C4, MOD-11)."""
    function: Callable = field(compare=False, default=None)
    column_names: tuple = ()

    def terms(self, d: int) -> list:
        return [("callable", j) for j in range(len(self.column_names))]

    def names(self, input_names) -> list[str]:
        return list(self.column_names)

    def transform(self, x, columns=None) -> np.ndarray:
        x = as_states(x)
        theta = np.asarray(self.function(x), dtype=np.float64)
        if theta.shape != (x.shape[0], len(self.column_names)):
            raise ValueError(f"library function returned shape {theta.shape}, expected "
                             f"{(x.shape[0], len(self.column_names))}")
        return theta if columns is None else theta[:, _cols(theta.shape[1], columns)]

    def params(self) -> dict:
        return {"type": "callable", "column_names": list(self.column_names)}


# --------------------------------------------------------------------------- concatenation
@dataclass(frozen=True)
class Concat(Library):
    """Column concatenation of libraries (`lib1 + lib2`). Terms may repeat across parts."""
    libraries: tuple = ()

    def _offsets(self, d):
        sizes = [lib.n_terms(d) for lib in self.libraries]
        return np.concatenate([[0], np.cumsum(sizes)]).astype(int)

    def terms(self, d: int) -> list:
        return [t for lib in self.libraries for t in lib.terms(d)]

    def names(self, input_names) -> list[str]:
        return [n for lib in self.libraries for n in lib.names(input_names)]

    def transform(self, x, columns=None) -> np.ndarray:
        x = as_states(x)
        off = self._offsets(x.shape[1])
        cols = _cols(int(off[-1]), columns)
        out = np.empty((x.shape[0], cols.size))
        for i, lib in enumerate(self.libraries):
            mask = (cols >= off[i]) & (cols < off[i + 1])
            if mask.any():
                out[:, mask] = lib.transform(x, cols[mask] - off[i])
        return out

    def params(self) -> dict:
        return {"type": "concat", "libraries": [lib.params() for lib in self.libraries]}


# --------------------------------------------------------------------------- subsets, tensors
@dataclass(frozen=True)
class Subset(Library):
    """`library` evaluated on input columns `inputs` (in that order)."""
    library: Library = None
    inputs: tuple = ()

    def __post_init__(self):
        if not isinstance(self.library, Library):
            raise TypeError("Subset needs a library")
        if not self.inputs or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                                  or i < 0 for i in self.inputs):
            raise ValueError(f"inputs must be a non-empty list of non-negative column indices, "
                             f"got {self.inputs!r}")
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError(f"inputs contain duplicates: {list(self.inputs)}")

    def _check(self, d):
        if max(self.inputs) >= d:
            raise ValueError(f"library inputs {list(self.inputs)} out of range for {d} input "
                             "columns (states followed by controls)")

    def terms(self, d: int) -> list:
        self._check(d)
        return [("on", self.inputs, t) for t in self.library.terms(len(self.inputs))]

    def n_terms(self, d: int) -> int:
        self._check(d)
        return self.library.n_terms(len(self.inputs))

    def names(self, input_names) -> list[str]:
        self._check(len(input_names))
        return self.library.names([input_names[i] for i in self.inputs])

    def transform(self, x, columns=None) -> np.ndarray:
        x = as_states(x)
        self._check(x.shape[1])
        return self.library.transform(x[:, list(self.inputs)], columns)

    def params(self) -> dict:
        return {"type": "subset", "inputs": list(self.inputs), "library": self.library.params()}


@dataclass(frozen=True)
class Tensor(Library):
    """Row-wise tensor product of libraries (`a * b`): columns θ_i^a · θ_j^b for every pair,
    index i·n_b + j (first factor outermost), names "name_a name_b" as PySINDy (LIB-04)."""
    libraries: tuple = ()

    def __post_init__(self):
        if len(self.libraries) < 2:
            raise ValueError("a tensor product needs at least two libraries")

    def _sizes(self, d):
        return [lib.n_terms(d) for lib in self.libraries]

    def terms(self, d: int) -> list:
        return [("tensor",) + c for c in product(*(lib.terms(d) for lib in self.libraries))]

    def n_terms(self, d: int) -> int:
        return int(np.prod(self._sizes(d)))

    def names(self, input_names) -> list[str]:
        return [" ".join(c) for c in product(*(lib.names(input_names) for lib in self.libraries))]

    def transform(self, x, columns=None) -> np.ndarray:
        x = as_states(x)
        sizes = self._sizes(x.shape[1])
        cols = _cols(int(np.prod(sizes)), columns)
        idx = np.unravel_index(cols, sizes) if cols.size else [np.zeros(0, int)] * len(sizes)
        out = np.ones((x.shape[0], cols.size))
        for lib, ix in zip(self.libraries, idx):
            need, inv = np.unique(ix, return_inverse=True)
            out *= lib.transform(x, need)[:, inv]
        return out

    def params(self) -> dict:
        return {"type": "tensor", "libraries": [lib.params() for lib in self.libraries]}


def parameterized(feature_library: Library, parameter_library: Library, n_states: int,
                  n_parameters: int) -> Tensor:
    """Parameterized library (SINDy-CP, LIB-17): every term of `parameter_library` on the
    parameters times every term of `feature_library` on the states, parameter terms outermost,
    names "<parameter term> <feature term>" (the term set, order and names of PySINDy's
    ParameterizedLibrary). Parameters are passed to fit like controls (`u=`, columns after
    the states; a constant column per trajectory for a fixed parameter value). The result is
    the plain Tensor of two Subsets, so it serializes like any library."""
    for name, v in (("n_states", n_states), ("n_parameters", n_parameters)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{name} must be a positive integer, got {v!r}")
    return Tensor((parameter_library.on(range(n_states, n_states + n_parameters)),
                   feature_library.on(range(n_states))))


def from_params(p: dict, functions=None) -> Library:
    p = dict(p)
    kind = p.pop("type")
    if kind == "polynomial":
        return Polynomial(**p)
    if kind == "fourier":
        return Fourier(**p)
    if kind in ("concat", "tensor"):
        parts = tuple(from_params(q, functions) for q in p["libraries"])
        return Concat(parts) if kind == "concat" else Tensor(parts)
    if kind == "subset":
        return Subset(from_params(p["library"], functions), tuple(p["inputs"]))
    if kind in ("custom", "callable"):
        if functions is None:
            raise ValueError(f"a {kind} library holds user functions that cannot be serialized; "
                             "pass library= when loading")
        return functions
    raise ValueError(f"unknown library type {kind!r}")
