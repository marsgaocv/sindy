"""Numerical-environment fingerprint for the bitwise data tests (M8d follow-up).

The frozen generator hashes and the reference-scale table were produced on the reference host
(glibc 2.27 libm, OpenBLAS SkylakeX kernels; research/m8d/CI_NUMERICS_DIAGNOSIS.md). Another
libm (e.g. glibc >= 2.28 `pow`, `sin`, `cos`: ~0.1-0.2 % of inputs differ by 1 ulp) or another
OpenBLAS kernel changes the generated bits, so bitwise equality is only a valid requirement where
the fingerprint below equals the recorded reference one. Elsewhere the tests run their
cross-platform check instead (never a skip), with the tolerances justified in the diagnosis.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy

REFERENCE = Path(__file__).parent / "data" / "numerics_reference.json"


def fingerprint() -> dict:
    x = np.random.default_rng(0).uniform(-30.0, 30.0, 20000)
    libm = hashlib.sha256()
    for v in x:                                   # scalar paths used by the generators
        libm.update(np.float64(np.float64(v) ** 2).tobytes())
        libm.update(np.float64(math.pow(abs(v), 1.5)).tobytes())
        libm.update(np.float64(np.sin(np.float64(v))).tobytes())
        libm.update(np.float64(np.cos(np.float64(v))).tobytes())
    for f in (np.sin, np.cos, np.exp):            # array paths
        libm.update(f(x / (10.0 if f is np.exp else 1.0)).tobytes())
    blas = hashlib.sha256()
    rng = np.random.default_rng(1)
    for m, k, n in ((2, 13, 1), (13, 2, 2), (6, 13, 6), (64, 64, 64), (200, 7, 3)):
        a, b = rng.standard_normal((m, k)), rng.standard_normal((k, n))
        blas.update((a @ b).tobytes())
    from scipy.integrate import solve_ivp           # the DOP853 stage sums the generators use
    sol = solve_ivp(lambda _t, z: [10 * (z[1] - z[0]), z[0] * (28 - z[2]) - z[1],
                                   z[0] * z[1] - 8 / 3 * z[2]],
                    (0.0, 5.0), [1.0, 2.0, 20.0], method="DOP853", rtol=1e-12, atol=1e-12,
                    t_eval=np.linspace(0.0, 5.0, 51))
    blas.update(sol.y.tobytes())
    return {"numpy": np.__version__, "scipy": scipy.__version__,
            "libm": libm.hexdigest(), "blas": blas.hexdigest()}


# Non-chaotic ODE data on another libm/BLAS: max |difference| / channel scale <= CROSS_RTOL against
# reference arrays. 20-40x below the generators' own integration error (2.3e-11..3.6e-11 against
# rtol=atol=1e-14 solutions); measured platform differences 1.1e-14 (glibc 2.43), 3.6e-14
# (Haswell/Zen BLAS), 4.1e-13 (Sandybridge BLAS); research/m8d/CI_NUMERICS_DIAGNOSIS.md.
CROSS_RTOL = 1e-12


def assert_close_to_scale(got: dict, ref: dict, rtol: float = CROSS_RTOL) -> None:
    """Same arrays (keys, dtypes, shapes) and values within rtol of each array's channel scale."""
    got = {k: v for k, v in got.items() if isinstance(v, np.ndarray)}
    assert sorted(got) == sorted(ref)
    for k, r in ref.items():
        assert got[k].dtype == r.dtype and got[k].shape == r.shape, k
        flat = r.reshape(-1, r.shape[-1]) if r.ndim >= 2 else None
        scale = (np.where(flat.std(axis=0) > 1e-12, flat.std(axis=0),
                          np.maximum(np.abs(flat.mean(axis=0)), 1.0))
                 if flat is not None else max(np.abs(r).max(initial=0.0), 1.0))
        assert np.max(np.abs(got[k] - r) / scale, initial=0.0) <= rtol, k


def is_reference() -> bool:
    return fingerprint() == json.loads(REFERENCE.read_text())


if __name__ == "__main__":                      # run on the reference host to (re)record
    REFERENCE.write_text(json.dumps(fingerprint(), indent=1) + "\n")
