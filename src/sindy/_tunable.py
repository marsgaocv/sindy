"""Tunable settings (API v2): a setting given as "auto" (search its default space) or as a list of
candidates is a tuning specification. Components holding one are resolved by `sindy.fit`; using
them directly raises."""
import numpy as np

AUTO = "auto"


def is_spec(v) -> bool:
    return (isinstance(v, str) and v == AUTO) or isinstance(v, (list, tuple))


def check(obj, name: str, ok, what: str):
    """Validate field `name` of a frozen dataclass: a plain value must satisfy ok(v); a list of
    candidates must be non-empty with every entry satisfying ok (stored as a tuple)."""
    v = getattr(obj, name)
    if isinstance(v, str) and v == AUTO:
        return
    if isinstance(v, (list, tuple)):
        if not v or not all(ok(c) for c in v):
            raise ValueError(f"{name} candidates must be a non-empty list of {what}, got {v!r}")
        object.__setattr__(obj, name, tuple(v))
        return
    if not ok(v):
        raise ValueError(f"{name} must be {what} (or \"auto\" / a list of candidates for "
                         f"sindy.fit to tune), got {v!r}")


def specs(obj, *names) -> dict:
    return {n: getattr(obj, n) for n in names if is_spec(getattr(obj, n))}


def refuse(obj, *names):
    s = specs(obj, *names)
    if s:
        k, v = next(iter(s.items()))
        raise ValueError(f"{type(obj).__name__}({k}={v!r}) is a tuning specification, not a "
                         "usable component: pass it to sindy.fit, which chooses the value on "
                         "validation data")


def nonneg(v) -> bool:
    return not isinstance(v, (bool, str)) and isinstance(v, (int, float, np.integer, np.floating)) \
        and v >= 0


def nonneg_int(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, np.integer)) and v >= 0
