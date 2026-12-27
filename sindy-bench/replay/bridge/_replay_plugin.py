"""pytest plugin (-p _replay_plugin): records exact node ids, per-phase outcomes, collection
errors and deselections to $REPLAY_RESULTS_LOG (JSON lines). It never alters tests."""
import json
import os


def _w(rec):
    with open(os.environ["REPLAY_RESULTS_LOG"], "a") as f:
        f.write(json.dumps(rec) + "\n")


def pytest_collectreport(report):
    if report.failed:
        _w({"type": "collect-error", "nodeid": report.nodeid, "longrepr": str(report.longrepr)})


def pytest_collection_modifyitems(session, config, items):
    _w({"type": "collected", "nodeids": [i.nodeid for i in items]})


def pytest_deselected(items):
    _w({"type": "deselected", "nodeids": [i.nodeid for i in items]})


def pytest_runtest_logreport(report):
    msg = ""
    if report.failed or report.skipped:
        lr = report.longrepr
        if isinstance(lr, tuple):                       # skip: (file, line, reason)
            msg = str(lr[2])
        else:
            msg = str(lr)
    _w({"type": "report", "nodeid": report.nodeid, "when": report.when,
        "outcome": report.outcome, "duration": report.duration, "longrepr": msg[-6000:],
        "crash": (getattr(getattr(report.longrepr, "reprcrash", None), "message", "") or "")[:2000]})
