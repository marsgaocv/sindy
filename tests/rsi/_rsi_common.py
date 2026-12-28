"""Constants shared by the RSI-I tooling tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TEMPLATES = ROOT / "tools" / "rsi" / "templates"
SECRET_LINES = "\n".join(
    f"evaluator-only line {i}: the outcome panel uses hidden configuration value number {i * 7}"
    for i in range(12))
