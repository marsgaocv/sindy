"""Readable tuning report: summary lines show a candidate table with one configuration column
per tuned setting. Display only: as_dict(), warnings and checks are unchanged (the frozen
benchmark adapters record them; the bitwise as_dict reference is in test_m8f_lag_step.py)."""
import warnings

import numpy as np
import pytest

import sindy
from sindy.select import SelectionReport


def _report(table, pool, chosen=0, criterion="derivative"):
    return SelectionReport(objective="discovery", criterion=criterion, rule="tolerance",
                           pool=pool, table=table, chosen=chosen, selection={"tolerance": 0.05},
                           split={"describe": "split"}, n_fits=3, wall_time=0.1, failures=[],
                           warnings=["w1"], settings={})


POOL = [{"differentiation": {"type": "finite_difference", "order": 2},
         "library": {"type": "polynomial", "degree": d},
         "optimizer": {"type": "stlsq", "threshold": thr, "alpha": 0.05}}
        for d, thr in [(2, 0.1), (2, 0.5), (3, 0.1)]]


def test_candidate_table_columns_and_order():
    table = [{"index": 0, "derivative": 0.3, "n_terms": 7},
             {"index": 1, "derivative": 0.1, "n_terms": 5},
             {"index": 2, "derivative": float("nan"), "n_terms": None, "failed": "X: y"}]
    rep = _report(table, POOL, chosen=0)
    lines = rep.candidate_lines()
    assert lines[0] == "  candidates (all 3 by validation derivative error; * = chosen):"
    head = lines[1].split()
    assert head == ["#", "degree", "threshold", "terms", "derivative"]  # alpha, diff. fixed
    rows = [ln.split() for ln in lines[2:]]
    assert [r[0] for r in rows] == ["1", "*0", "2"]                    # best first, failed last
    assert rows[0] == ["1", "2", "0.5", "5", "0.1"]
    assert rows[2][-1] == "failed" and rows[2][-2] == "-"
    assert lines == [ln for ln in rep.summary_lines() if ln in lines]
    assert "  warning: w1" in rep.summary_lines()


def test_chosen_is_always_shown_and_long_pools_are_cut():
    pool = [dict(POOL[0], optimizer={"type": "stlsq", "threshold": 0.01 * i, "alpha": 0.05})
            for i in range(20)]
    table = [{"index": i, "derivative": float(i), "n_terms": 3} for i in range(20)]
    rep = _report(table, pool, chosen=17)
    lines = rep.candidate_lines(n=5)
    assert "best 5 of 20" in lines[0]
    ids = [ln.split()[0] for ln in lines[2:]]
    assert ids == ["0", "1", "2", "3", "*17"]


def test_no_table_without_scores_and_as_dict_keys():
    rep = _report([], POOL, chosen=0)
    assert rep.candidate_lines() == []
    d = rep.as_dict()
    # schema 2 (E1, D-0046) adds only the "schema" key; checks stay out of as_dict()
    assert d["schema"] == 2
    assert set(d) == {"schema", "objective", "criterion", "rule", "pool", "table", "chosen",
                      "chosen_config", "selection", "split", "n_fits", "wall_time", "failures",
                      "warnings", "settings", "refit", "fallback"}


def test_real_tuning_reports_show_their_settings():
    t = np.arange(0, 12, 0.02)
    x = np.c_[np.sin(t), np.cos(t)] + 0.01 * np.random.default_rng(0).standard_normal((600, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sindy.fit(x, t, autotune=True)
        h = sindy.fit(x[:, :1], 0.02, lags="auto")
    s = m.summary()
    assert "candidates (best 8 of" in s and "threshold" in s and "differentiation" in s
    hs = "\n".join(h.selection.summary_lines())
    assert "lags" in hs.split("candidates (")[1] and "rollout" in hs
