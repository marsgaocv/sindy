"""The public API is frozen: API v2 (M8b, D-0039) in docs/contracts/API_v2.json; the M7 snapshot
docs/contracts/API_v1.json is kept unchanged as the v1 record.

Any change to a public name, kind, signature, default, dataclass field, base class, public member
or docstring first line of `sindy`, its public submodules or `sindy.compat.pysindy` fails here.
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("api_snapshot",
                                               ROOT / "sindy-bench" / "tools" / "api_snapshot.py")
api_snapshot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(api_snapshot)

HOW = """
The public API differs from the frozen snapshot docs/contracts/API_v2.json.
If the change is a mistake, revert it. If it is deliberate:
  1. record a decision (./h log decision "...") stating the API change and why;
  2. note it in docs/contracts/CONTRACTS-v0.md (changelog) and the release notes;
  3. regenerate:  ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/api_snapshot.py --write
  4. commit the regenerated JSON together with the change.
Differences (+ added, - removed, ~ changed):
"""


def test_public_api_matches_frozen_snapshot():
    frozen = json.loads(api_snapshot.SNAPSHOT.read_text(encoding="utf-8"))
    current = json.loads(api_snapshot.dumps(api_snapshot.build()))
    d = api_snapshot.diff(frozen, current)
    assert not d, HOW + "\n".join(d)


def test_snapshot_covers_the_declared_public_surface():
    frozen = json.loads(api_snapshot.SNAPSHOT.read_text(encoding="utf-8"))
    import sindy
    top = frozen["modules"]["sindy"]
    assert set(top["__all__"]) == set(sindy.__all__)
    assert set(top["objects"]) >= set(sindy.__all__)
    for mod in ("pde", "weak", "ensemble", "select", "baselines", "forecasting"):
        assert f"sindy.{mod}" in frozen["modules"], mod
    compat = frozen["modules"]["sindy.compat.pysindy"]
    assert {"SINDy", "STLSQ", "PolynomialLibrary"} <= set(compat["objects"])
    assert compat["refused"]["TrappingSR3"] == "OPT-20"
