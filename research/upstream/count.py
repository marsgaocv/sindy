"""Count capability rows and run the FEATURE_MATRIX section 16 consistency checks.

Superseded counters (FM-v1 count.py, FM-v1.1 count_v11.py) parsed the hand-written matrix. The rows are now
curated in research/upstream/capability_rows.jsonl and the checks live in inventory.py (matrix_checks), which
every regeneration runs. This wrapper runs the same checks without the upstream clone:

    python research/upstream/count.py            # exit 1 on any violation or render drift
"""
import importlib.util
import sys
from pathlib import Path

UP = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("inventory", UP / "inventory.py")
inv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inv)
rows, prs = inv.load_capability_rows(UP / "capability_rows.jsonl")
text = (UP.parents[1] / "FEATURE_MATRIX.md").read_text()
new, _, problems = inv.render_matrix(text, rows, prs)
problems += inv.matrix_checks(rows, prs, new)
if new != text:
    problems.append("FEATURE_MATRIX.md differs from the render of capability_rows.jsonl (run inventory.py)")
print("\n".join(inv.render_counts_block(rows, prs)))
for p in problems:
    print("PROBLEM:", p)
sys.exit(1 if problems else 0)
