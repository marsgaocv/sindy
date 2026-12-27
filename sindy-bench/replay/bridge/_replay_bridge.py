"""Runtime half of the replay bridge: builds the `pysindy` namespace from `_replay_table.TABLE`.

Rules (sindy-bench/replay/README.md):
* candidate names come only from `sindy.compat.pysindy`; nothing is imported from upstream;
* placeholders let a module collect, and fail visibly at first use with
  NotImplementedError("bridge placeholder: <name> (capability <ID>)");
* every placeholder use, third-party stub use and compat NotImplementedError is appended to
  $REPLAY_TOUCH_LOG with the current test id, so a test that *passed* only because a placeholder
  raised (e.g. under pytest.raises(Exception)) is never counted as an unchanged pass.
"""
from __future__ import annotations

import json
import os
import sys
import types

import _replay_table as T


def touch(kind, name, cap, detail=""):
    path = os.environ.get("REPLAY_TOUCH_LOG")
    if not path:
        return
    rec = {"test": os.environ.get("PYTEST_CURRENT_TEST", "<collection>"), "kind": kind,
           "name": name, "cap": cap, "detail": str(detail)[:300]}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


class MissingEnvironmentStub(ImportError):
    """A third-party module that the candidate environment does not provide was used."""


def _ph_error(name, cap):
    touch("placeholder", name, cap)
    return NotImplementedError(f"bridge placeholder: {name} (capability {cap})")


def placeholder_function(name, cap):
    def f(*args, **kwargs):
        raise _ph_error(name, cap)
    f.__name__ = f.__qualname__ = name.rsplit(".", 1)[-1]
    f._bridge_placeholder = (name, cap)
    return f


def placeholder_class(name, cap):
    """Instantiation is inert (upstream tests build optimizers inside @parametrize at collection
    time); any attribute, call or operator on an instance raises."""
    short = name.rsplit(".", 1)[-1]

    def __init__(self, *args, **kwargs):
        touch("placeholder-init", name, cap)

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        raise _ph_error(f"{name}.{attr}", cap)

    def _raise(self, *a, **k):
        raise _ph_error(name, cap)

    ns = {"__init__": __init__, "__getattr__": __getattr__, "__module__": "pysindy",
          "_bridge_placeholder": (name, cap), "__repr__": lambda self: f"<placeholder {short}>"}
    for op in ("__call__", "__add__", "__radd__", "__mul__", "__rmul__", "__iter__", "__len__",
               "__getitem__", "__array__", "__reduce_ex__"):
        ns[op] = _raise
    return _PlaceholderMeta(short, (), ns)


class _PlaceholderMeta(type):
    """Class-level attribute access (`TrappingSR3._build_PL`) raises a placeholder error too."""

    def __getattr__(cls, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        name, cap = cls._bridge_placeholder
        raise _ph_error(f"{name}.{attr}", cap)


def _placeholder_module(modname, cap):
    m = types.ModuleType(modname, f"bridge placeholder module ({cap})")
    m.__path__ = []

    def __getattr__(attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return placeholder_function(f"{modname}.{attr}",
                                    T.MODULE_ATTR_CAPS.get(f"{modname}.{attr}", cap))
    m.__getattr__ = __getattr__
    return m


def _wrap_compat_nyi(compat):
    """Log (do not alter) every NotImplementedError the compat layer constructs."""
    orig = compat._nyi
    if getattr(orig, "_replay_wrapped", False):
        return

    def _nyi(cap, what):
        touch("compat-nyi", what, cap)
        return orig(cap, what)
    _nyi._replay_wrapped = True
    compat._nyi = _nyi


class _Deferred:
    def __init__(self, err):
        self._err = err

    def __getattr__(self, attr):
        raise self._err


def _lazy_wrapped(compat):
    """DIAGNOSTIC ONLY (REPLAY_DIAGNOSTIC=lazy-wrapped, never in a replay count): defer the
    compat WrappedOptimizer construction-time NotImplementedError to first use, so a module whose
    @parametrize builds an unsupported WrappedOptimizer can still be collected and inspected."""
    class WrappedOptimizer(compat.WrappedOptimizer):
        def __init__(self, *a, **k):
            try:
                super().__init__(*a, **k)
            except NotImplementedError as e:
                self.native = _Deferred(e)
    return WrappedOptimizer


def build(root):
    """Populate `root` (the bridge's `pysindy` package) and register all submodules."""
    from sindy.compat import pysindy as compat
    import _replay_fixtures as fixtures
    _wrap_compat_nyi(compat)
    root.__path__ = []          # no file-based submodule lookup: unknown pysindy.* cannot import
    mods = {"pysindy": root}
    for modname in [*T.TABLE, *T.MODULE_PLACEHOLDERS]:
        parts = modname.split(".")
        for i in range(2, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in mods:
                mods[sub] = (_placeholder_module(sub, T.MODULE_PLACEHOLDERS[sub])
                             if sub in T.MODULE_PLACEHOLDERS else types.ModuleType(sub))
                mods[sub].__path__ = []
                setattr(mods[".".join(parts[:i - 1])], parts[i - 1], mods[sub])
    for modname, names in T.TABLE.items():
        m = mods[modname]
        for n, src in names.items():
            if src == T.C:
                obj = getattr(compat, n)          # AttributeError here = table bug, not a redirect
                if n == "WrappedOptimizer" and os.environ.get("REPLAY_DIAGNOSTIC") == "lazy-wrapped":
                    obj = _lazy_wrapped(compat)
            elif src[0] == "fixture":
                obj = getattr(fixtures, n)
            elif src[0] == "warning":
                obj = type(n, (UserWarning,), {"__module__": modname,
                                                "_bridge_placeholder": (n, src[1])})
            elif n[:1].isupper():
                obj = placeholder_class(f"{modname}.{n}", src[1])
            else:
                obj = placeholder_function(f"{modname}.{n}", src[1])
            setattr(m, n, obj)
    for name, m in mods.items():
        if name != "pysindy":
            sys.modules[name] = m
    root.__replay_bridge__ = True
    root.__candidate__ = compat.__file__


def stub_module(g, name):
    """Fill a third-party stub package's globals (`jax`, `cvxpy`, `derivative`)."""
    reason = T.THIRD_PARTY_STUBS[name]
    g["__replay_stub__"] = reason

    def __getattr__(attr):
        """`from cvxpy import X` / `cp.X` succeed; calling X raises (and is logged)."""
        if attr.startswith("__"):
            raise AttributeError(attr)

        def missing(*a, **k):
            touch("missing-env", f"{name}.{attr}", name, reason)
            raise MissingEnvironmentStub(f"missing environment stub: {name}.{attr} ({name} is "
                                         f"not installed in the candidate environment: {reason})")
        missing.__name__ = attr
        return missing
    g["__getattr__"] = __getattr__
