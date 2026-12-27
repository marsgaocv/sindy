"""Shared helpers for the upstream bug reproducers (registry-agent).

Every reproducer prints a header with the interpreter and the PySINDy build under test,
then details, then exactly one final line: RESULT: REPRODUCED | NOT_REPRODUCED | NOT_APPLICABLE.
It exits 0 in all three cases; a nonzero exit means the script itself crashed unexpectedly.
PySINDy is never used as ground truth: each script computes the expected answer independently.
"""
import os
import sys
import warnings


def header(bug_id, title):
    import numpy
    import scipy
    import sklearn
    import pysindy

    print(f"{bug_id}: {title}")
    print(
        f"python {sys.version.split()[0]} | pysindy {pysindy.__version__} "
        f"@ {os.path.dirname(os.path.abspath(pysindy.__file__))} | numpy {numpy.__version__} "
        f"| scipy {scipy.__version__} | sklearn {sklearn.__version__}"
    )
    return pysindy


def call(fn, *args, **kwargs):
    """Run fn; return (value, exception, list_of_warning_messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            val, exc = fn(*args, **kwargs), None
        except Exception as e:  # noqa: BLE001 - we report the exception as data
            val, exc = None, e
            _abort_if_env_incompatible(e)
    msgs = [f"{x.category.__name__}: {x.message}" for x in w]
    return val, exc, msgs


def _abort_if_env_incompatible(e):
    """pysindy 2.0.0 calls sklearn's private _preprocess_data with the pre-1.6 return arity; in the
    sklearn 1.9 environment every optimizer fit fails that way. That is an environment mismatch,
    not evidence for or against a bug, so stop with exit code 3 (recorded as UNTESTED)."""
    tb = e.__traceback__
    frames = []
    while tb is not None:
        frames.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    if isinstance(e, ValueError) and "too many values to unpack" in str(e) and "fit" in frames:
        import traceback
        if any("_preprocess_data" in line for line in traceback.format_exception(e)):
            print("ENVIRONMENT INCOMPATIBILITY (sklearn _preprocess_data arity):", e)
            sys.exit(3)


def fmt_exc(e):
    return "no exception" if e is None else f"{type(e).__name__}: {str(e)[:200]}"


def result(reproduced, why=""):
    if why:
        print(why)
    print("RESULT: REPRODUCED" if reproduced else "RESULT: NOT_REPRODUCED")
    sys.exit(0)


def not_applicable(why):
    print(why)
    print("RESULT: NOT_APPLICABLE")
    sys.exit(0)
