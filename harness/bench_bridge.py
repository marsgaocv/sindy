"""Bridge from the generic runner to the SINDy-Bench evaluator (data prep + scoring).

A case with the opt-in parameter `bench_v2` (SINDy-Bench protocol v2) is prepared and scored by
`sindy_bench.evaluate_v2`, which runs the unchanged v1 evaluator and adds the bench-v2 block;
every other case goes to `sindy_bench.evaluate` exactly as before.
"""
import sys

from .config import ROOT

sys.path.insert(0, str(ROOT / "sindy-bench"))
from sindy_bench import evaluate, evaluate_v2  # noqa: E402


def prepare(case, artifact_dir):
    if evaluate_v2.config_of(case) is not None:
        return evaluate_v2.prepare(case, artifact_dir)
    return evaluate.prepare(case, artifact_dir)


def score(prep, result):
    if "v2" in prep:
        return evaluate_v2.score(prep, result)
    return evaluate.score(prep, result)


def applies(case) -> bool:
    """Bench data/scoring applies only to registered systems (pilot microbenchmarks opt out)."""
    from sindy_bench import systems
    return case["system"] in systems.REGISTRY
