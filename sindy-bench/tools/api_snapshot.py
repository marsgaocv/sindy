"""Public-API snapshot of the `sindy` package (M7 API freeze, docs/plans/M7.md workstream 5).

Introspects the public surface -- names, kinds, signatures, parameter defaults, bases, public
members and docstring first lines -- of `sindy`, its public submodules and the compatibility
layer `sindy.compat.pysindy`, and writes it as canonical JSON to docs/contracts/API_v1.json.
`tests/sindy/test_api_frozen.py` rebuilds the snapshot and fails on any difference.

What is public:
* a module with `__all__`: exactly the names in `__all__`, plus (flagged `in_all: false`) any
  other non-underscore name the module itself defines (e.g. compat helpers reachable as
  `ps.get_prox`);
* a module without `__all__`: every non-underscore name the module itself defines (objects whose
  `__module__` is that module); imported helpers such as `np` are not part of its API;
* class members: non-underscore attributes defined by a class in the `sindy` package (members
  inherited from `object`, `Exception`, `scikit-learn` and the like are not ours to freeze),
  plus `__init__` / `__call__` when the class defines them;
* compat refusals: names that `sindy.compat.pysindy` deliberately refuses with an actionable
  NotImplementedError (its `_UNAVAILABLE` table) are recorded with their capability ID.

Defaults are recorded by `repr` with memory addresses removed.

    python sindy-bench/tools/api_snapshot.py            # print the snapshot
    python sindy-bench/tools/api_snapshot.py --write    # rewrite docs/contracts/API_v1.json
    python sindy-bench/tools/api_snapshot.py --check    # exit 1 and print a diff on change

Updating the frozen snapshot is a deliberate API change: record a decision (D-xxxx), note it in
docs/contracts/CONTRACTS-v0.md / the changelog, then run with --write and commit the JSON.
"""
from __future__ import annotations

import argparse
import dataclasses
import enum
import importlib
import inspect
import json
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "docs" / "contracts" / "API_v2.json"     # API_v1.json: frozen M7 snapshot (kept)
FORMAT = "sindy-api-snapshot/v1"
MODULES = ["sindy", "sindy.pde", "sindy.weak", "sindy.ensemble", "sindy.select",
           "sindy.baselines", "sindy.forecasting", "sindy.compat", "sindy.compat.pysindy"]
_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_DUNDER_KEPT = ("__init__", "__call__")


def _clean(text: str) -> str:
    return _ADDR.sub("", text)


def _doc1(obj) -> str | None:
    doc = inspect.getdoc(obj)
    if not doc:
        return None
    for line in doc.splitlines():
        if line.strip():
            return line.strip()
    return None


def _sig(obj):
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None, None
    params = {}
    for p in sig.parameters.values():
        default = "<required>" if p.default is p.empty else _clean(repr(p.default))
        params[p.name] = f"{p.kind.name}: {default}"
    return _clean(str(sig)), {"parameters": params}


def _ours(cls) -> bool:
    return (getattr(cls, "__module__", "") or "").split(".")[0] == "sindy"


def _qual(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _member(cls, name):
    """Describe class member `name` from the first class in the MRO that defines it."""
    for owner in cls.__mro__:
        if name in vars(owner):
            raw = vars(owner)[name]
            break
    else:  # pragma: no cover - dir() and the MRO disagree
        return None
    if not _ours(owner):
        return None
    entry = {"defined_in": _qual(owner)}
    if isinstance(raw, staticmethod):
        entry["kind"] = "staticmethod"
        fn = raw.__func__
    elif isinstance(raw, classmethod):
        entry["kind"] = "classmethod"
        fn = getattr(cls, name)
    elif isinstance(raw, property):
        entry["kind"] = "property"
        entry["settable"] = raw.fset is not None
        entry["doc"] = _doc1(raw)
        return entry
    elif isinstance(raw, (types.FunctionType, types.MethodType)):
        entry["kind"] = "method"
        fn = raw
    elif isinstance(raw, (types.MemberDescriptorType, types.GetSetDescriptorType)):
        entry["kind"] = "slot"
        return entry
    elif inspect.isclass(raw):
        entry["kind"] = "nested_class"
        entry["name"] = _qual(raw)
        return entry
    else:
        entry["kind"] = "attribute"
        entry["type"] = type(raw).__name__
        if isinstance(raw, (bool, int, float, str, tuple, frozenset, type(None))):
            entry["value"] = _clean(repr(raw))
        return entry
    entry["signature"], detail = _sig(fn)
    if detail:
        entry.update(detail)
    entry["doc"] = _doc1(fn)
    return entry


def _class(cls):
    kind = "class"
    if issubclass(cls, Warning):
        kind = "warning"
    elif issubclass(cls, BaseException):
        kind = "exception"
    elif issubclass(cls, enum.Enum):
        kind = "enum"
    elif dataclasses.is_dataclass(cls):
        kind = "dataclass"
    entry = {"kind": kind, "qualname": _qual(cls), "doc": _doc1(cls),
             "bases": [_qual(b) for b in cls.__bases__]}
    if "__init__" in vars(cls) or "__new__" in vars(cls) or dataclasses.is_dataclass(cls):
        entry["signature"], detail = _sig(cls)
        if detail:
            entry["parameters"] = detail["parameters"]
    if dataclasses.is_dataclass(cls):
        entry["fields"] = [{"name": f.name,
                            "default": (None if f.default is dataclasses.MISSING
                                        else _clean(repr(f.default))),
                            "has_default_factory": f.default_factory is not dataclasses.MISSING}
                           for f in dataclasses.fields(cls)]
        params = getattr(cls, "__dataclass_params__", None)
        if params is not None:
            entry["frozen"] = bool(params.frozen)
    if kind == "enum":
        entry["members"] = {m.name: _clean(repr(m.value)) for m in cls}
        return entry
    members = {}
    for name in sorted(set(dir(cls))):
        if name.startswith("_") and name not in _DUNDER_KEPT:
            continue
        if name in _DUNDER_KEPT and not any(name in vars(k) for k in cls.__mro__ if _ours(k)):
            continue
        m = _member(cls, name)
        if m is not None:
            members[name] = m
    entry["members"] = members
    return entry


def _object(obj):
    if inspect.isclass(obj):
        return _class(obj)
    if isinstance(obj, types.ModuleType):
        return {"kind": "module", "name": obj.__name__, "doc": _doc1(obj)}
    if callable(obj):
        entry = {"kind": "function", "qualname": f"{getattr(obj, '__module__', '?')}."
                                                  f"{getattr(obj, '__qualname__', '?')}",
                 "doc": _doc1(obj)}
        entry["signature"], detail = _sig(obj)
        if detail:
            entry.update(detail)
        return entry
    entry = {"kind": "constant", "type": type(obj).__name__}
    if isinstance(obj, (bool, int, float, str, tuple, frozenset, type(None))):
        entry["value"] = _clean(repr(obj))
    return entry


def _module(modname):
    mod = importlib.import_module(modname)
    declared = getattr(mod, "__all__", None)
    defined = sorted(n for n, o in vars(mod).items()
                     if not n.startswith("_") and getattr(o, "__module__", None) == modname)
    names = list(declared) if declared is not None else defined
    extra = [n for n in defined if declared is not None and n not in declared]
    objects = {}
    for n in sorted(set(names) | set(extra)):
        obj = getattr(mod, n)
        entry = _object(obj)
        if declared is not None:
            entry["in_all"] = n in declared
        objects[n] = entry
    out = {"doc": _doc1(mod), "has___all__": declared is not None,
           "__all__": sorted(declared) if declared is not None else None, "objects": objects}
    refused = getattr(mod, "_UNAVAILABLE", None)
    if isinstance(refused, dict):
        out["refused"] = dict(sorted(refused.items()))
    return out


def build() -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    import sindy
    where = Path(sindy.__file__).resolve()
    if ROOT / "src" not in where.parents:
        raise RuntimeError(f"imported sindy from {where}, not from {ROOT / 'src'}")
    snap = {"format": FORMAT,
            "note": "Generated by sindy-bench/tools/api_snapshot.py; do not edit by hand.",
            "modules": {m: _module(m) for m in MODULES}}
    return snap


def dumps(snap) -> str:
    return json.dumps(snap, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def _flatten(node, prefix=""):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            out.update(_flatten(v, f"{prefix}/{k}" if prefix else str(k)))
        return out or {prefix: "{}"}
    if isinstance(node, list) and node and all(isinstance(v, dict) and "name" in v for v in node):
        out = {}
        for i, v in enumerate(node):
            out.update(_flatten(v, f"{prefix}[{i}:{v['name']}]"))
        return out
    return {prefix: json.dumps(node, sort_keys=True)}


def diff(old: dict, new: dict, limit: int = 60) -> list[str]:
    """Human-readable list of the paths that differ between two snapshots."""
    a, b = _flatten(old), _flatten(new)
    lines = []
    for k in sorted(set(a) | set(b)):
        if k not in a:
            lines.append(f"+ {k} = {b[k]}")
        elif k not in b:
            lines.append(f"- {k} (was {a[k]})")
        elif a[k] != b[k]:
            lines.append(f"~ {k}: {a[k]} -> {b[k]}")
    if len(lines) > limit:
        lines = lines[:limit] + [f"... and {len(lines) - limit} more"]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help=f"rewrite {SNAPSHOT.relative_to(ROOT)}")
    g.add_argument("--check", action="store_true", help="compare with the frozen snapshot")
    args = ap.parse_args(argv)
    snap = build()
    if args.write:
        SNAPSHOT.write_text(dumps(snap), encoding="utf-8")
        print(f"wrote {SNAPSHOT.relative_to(ROOT)}")
        return 0
    if args.check:
        old = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        d = diff(old, json.loads(dumps(snap)))
        print("\n".join(d) if d else "API snapshot unchanged")
        return 1 if d else 0
    sys.stdout.write(dumps(snap))
    return 0


if __name__ == "__main__":
    sys.exit(main())
