import sys, numpy as np
sys.path[:0] = ["src", "sindy-bench"]
sys.path.insert(0, "tests/bench")
from sindy_bench import systems, refscale
import importlib.util as u; sp=u.spec_from_file_location("rh","sindy-bench/tools/registry_hashes.py"); registry_hashes=u.module_from_spec(sp); sp.loader.exec_module(registry_hashes)
for n in ["hopf_mu","pendulum","forced_oscillator","henon","lorenz","oscillator"]:
    print(n, registry_hashes.array_hash(systems.generate(n, 0))[:12])
for s, ov in (("oscillator", {}), ("henon", {})):
    print(s, repr(refscale.compute(s, ov)))
