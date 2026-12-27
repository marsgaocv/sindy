"""Bridge from the generic runner to the SINDy-Bench evaluator (data prep + scoring)."""
import sys

from .config import ROOT

sys.path.insert(0, str(ROOT / "sindy-bench"))
from sindy_bench import evaluate  # noqa: E402

prepare = evaluate.prepare
score = evaluate.score
