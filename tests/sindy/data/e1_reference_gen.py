"""Reference for tests/sindy/test_e1_defaults.py, generated with the package BEFORE E1
(git d589931037): `python e1_reference_gen.py OUT.npz` with that tree's src on PYTHONPATH.
cases() is also called by the test with the current package and explicit pre-E1 settings."""
import json
import sys
import warnings

import numpy as np

import sindy
from sindy.select import Options


def _data():
    rng = np.random.default_rng(6601)
    t = np.arange(1200) * 0.01
    a = np.c_[np.cos(t) * np.exp(-0.05 * t), -np.sin(t) * np.exp(-0.05 * t)]
    return t, a + 0.01 * rng.standard_normal(a.shape)


def cases(pre_e1_explicit=False):
    """Untuned fit, discovery autotune and forecasting autotune. With pre_e1_explicit the
    current package is called with the pre-E1 settings spelled out."""
    t, x = _data()
    xv = x[:, ::-1].copy()
    d_kw = {"tuning": Options(criterion="derivative")} if pre_e1_explicit else {}
    f_kw = {"tuning": Options(horizons=(10, 25, 50))} if pre_e1_explicit else {}
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = sindy.fit(x, 0.01)
        md = sindy.fit(x, 0.01, autotune=True, **d_kw)
        mf = sindy.fit(x, 0.01, autotune=True, objective="forecasting", validation=xv, **f_kw)
    out["untuned_coef"] = m0.coefficients()
    for k, m in (("disc", md), ("fore", mf)):
        r = m.selection
        out[k + "_coef"] = m.coefficients()
        out[k + "_chosen"] = np.array(r.chosen)
        out[k + "_table"] = np.array(json.dumps(r.as_dict()["table"], sort_keys=True))
    return out


if __name__ == "__main__":
    np.savez(sys.argv[1], **cases())
