"""Writes m8f_reference.npz: outputs of the package BEFORE lag_step, PDE simulation and the new
simulate defaults existed (run once with PYTHONPATH pointing at that source tree, commit
af9649b317). tests/sindy/test_m8f_lag_step.py checks the current package reproduces them bit
for bit (default behaviour unchanged)."""
import json
import sys
import warnings

import numpy as np

import sindy


def cases(pre_e1_explicit=False):
    """pre_e1_explicit: spell out the discovery criterion that was the default when the
    reference was written (derivative; E1, D-0046 made rollout the default)."""
    t = np.arange(0, 30, 0.02)
    x = np.c_[np.sin(t) + 0.3 * np.sin(2.1 * t), np.cos(1.3 * t)]
    u = np.c_[np.sin(0.7 * t)]
    out = {}
    m = sindy.fit(x, 0.02, lags=3)
    out["delay_coef"] = m.coefficients()
    out["delay_forecast"] = m.forecast(steps=200).x
    out["delay_simulate"] = m.simulate(x[:3], steps=100).x
    out["delay_call"] = m(x[:50])
    mu = sindy.fit(x, 0.02, lags=4, u=u)
    out["delayu_coef"] = mu.coefficients()
    out["delayu_forecast"] = mu.forecast(steps=50, u=np.c_[np.sin(0.7 * (30 + 0.02 *
                                                                          np.arange(51)))]).x
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ma = sindy.fit(x[:, :1], 0.02, lags="auto")
    out["auto_lags"] = np.array([ma.lags])
    out["auto_forecast"] = ma.forecast(steps=100).x
    rep = ma.selection.as_dict()
    rep.pop("wall_time")
    rep.pop("schema", None)              # report schema 2 (E1) adds only this key
    out["auto_report"] = np.array(json.dumps(rep, sort_keys=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = {"tuning": sindy.select.Options(criterion="derivative")} if pre_e1_explicit else {}
        mt = sindy.fit(x[:600], t[:600], autotune=True, **kw)
    rep = mt.selection.as_dict()
    rep.pop("wall_time")
    rep.pop("schema", None)              # report schema 2 (E1) adds only this key
    out["tuned_report"] = np.array(json.dumps(rep, sort_keys=True))
    out["tuned_coef"] = mt.coefficients()
    ode = sindy.fit(x, t)
    out["ode_simulate"] = ode.simulate(x[0], t[:300]).x
    out["ode_simulate_rk45"] = ode.simulate(x[0], t[:300], method="RK45", rtol=1e-8).x
    out["ode_forecast"] = ode.forecast(steps=100).x
    return out


if __name__ == "__main__":
    np.savez(sys.argv[1], **cases())
