"""M7 registry verification: refinement and reference checks of the systems added at M7.

Writes results/reports/m7_registry_verification.json. Deterministic; sindy-dev, ~1-2 minutes:
    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/m7_registry_verify.py
The same functions (sindy_bench.registry_checks) are asserted by tests/bench/test_m7_registry.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
from sindy_bench import registry_checks as R  # noqa: E402
from sindy_bench import systems  # noqa: E402


def main():
    res = {"tool": "sindy-bench/tools/m7_registry_verify.py", "seed": R.SEED,
           "generator": systems.GENERATOR_VERSION, "ode": {}, "pde": {}}
    for name in R.ODE_SYSTEMS:
        res["ode"][name] = {"truth_residual": R.ode_truth_residual(name),
                            "refinement": R.ode_refinement(name),
                            "radau_reference": R.ode_second_integrator(name)}
    res["ode"]["lorenz96"]["energy_budget"] = R.lorenz96_energy_budget()
    res["ode"]["fitzhugh_nagumo"]["fixed_point"] = R.fhn_fixed_point()
    res["ode"]["henon_heiles"]["energy_drift"] = R.henon_heiles_energy_drift()
    res["ode"]["forced_duffing"]["energy_balance"] = R.forced_duffing_energy_balance()
    res["truth_under_overrides"] = {
        f"{n}:{json.dumps(o, sort_keys=True)}": R.ode_truth_residual(n, o)
        for n, o in R.OVERRIDE_CASES}
    for name in R.PDE_SYSTEMS:
        res["pde"][name] = {"truth_residual": R.pde_truth_residual(name),
                            "time_refinement": R.pde_time_refinement(name),
                            "space_refinement": R.pde_space_refinement(name)}
    res["pde"]["kdv"]["soliton_reference"] = R.kdv_soliton_reference()
    res["pde"]["kdv"]["invariants"] = R.kdv_invariants()
    res["pde"]["kuramoto_sivashinsky"]["dop853_reference"] = R.ks_second_integrator()
    dest = ROOT / "results" / "reports" / "m7_registry_verification.json"
    dest.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
