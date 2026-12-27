"""Matched-functionality code-size comparison: upstream PySINDy v2.1.0 vs sindy (M3).

Upstream side: only the top-level classes/functions that implement M3-matched capabilities
(SINDy ODE path, polynomial/Fourier/custom/identity/concat libraries, STLSQ/SR3/wrapped Lasso,
FD/smoothed FD, input validation, prox utilities).  Unmatched siblings in the same files
(DiscreteSINDy, TensoredLibrary, EnsembleOptimizer, constraint reordering, trimming projection)
are excluded.  Matched classes still contain some unmatched branches (control u, trimming,
weighted regularizers, axes generality); this is stated, not subtracted.  The AxesArray
infrastructure (utils/_axes.py) is reported separately because every upstream path goes through it.
Counting rules are sindy-bench/tools/code_counts.py (same for both sides).
Usage: python research/m3/complexity_matched.py > results/reports/m3_complexity_matched.json
"""
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench" / "tools"))
import code_counts as cc  # noqa: E402

UP = Path("/home/mars/sindy_upstream/pysindy-v2.1.0/pysindy")
OURS = Path(__file__).resolve().parents[2] / "src" / "sindy"
ALL = None
UPSTREAM = {
    "_core.py": ["_BaseSINDy", "SINDy", "_zip_like_sequence", "_check_multiple_trajectories",
                 "_adapt_to_multiple_trajectories", "_comprehend_and_validate_inputs"],
    "feature_library/base.py": ["BaseFeatureLibrary", "x_sequence_or_item", "ConcatLibrary"],
    "feature_library/polynomial_library.py": ALL,
    "feature_library/fourier_library.py": ALL,
    "feature_library/custom_library.py": ALL,
    "optimizers/base.py": ["_rescale_data", "_preprocess_data", "_BaseOptimizer", "BaseOptimizer",
                           "_normalize_features"],
    "optimizers/stlsq.py": ALL,
    "optimizers/sr3.py": ALL,
    "optimizers/wrapped_optimizer.py": ALL,
    "differentiation/base.py": ALL,
    "differentiation/finite_difference.py": ALL,
    "differentiation/smoothed_finite_difference.py": ALL,
    "utils/base.py": ["flatten_2d_tall", "validate_input", "validate_no_reshape", "drop_nan_samples",
                      "_validate_prox_and_reg_inputs", "get_prox", "_prox_l0", "_prox_l1", "_prox_l2",
                      "_regularization_l0", "_regularization_l1", "_regularization_l2",
                      "get_regularization"],
}
INFRA = {"utils/_axes.py": ALL}


def measure(path, names):
    src = path.read_text()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    nodes = [n for n in tree.body if names is None or
             (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names)]
    if names is not None:
        missing = set(names) - {n.name for n in nodes}
        assert not missing, (path, missing)
    if names is None:
        text = src
        fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    else:
        text = "".join("".join(lines[(n.decorator_list[0].lineno if n.decorator_list else n.lineno) - 1:
                                     n.end_lineno]) + "\n" for n in nodes)
        fns = [f for n in nodes for f in ast.walk(n) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
    ccs = [cc.cc(f) for f in fns]
    return {"sloc": cc.sloc(text), "functions": len(fns), "cc_sum": sum(ccs),
            "cc_max": max(ccs, default=0), "cc_mean": round(sum(ccs) / len(ccs), 2) if ccs else 0}


def total(parts):
    t = {k: sum(p[k] for p in parts.values()) for k in ("sloc", "functions", "cc_sum")}
    t["cc_max"] = max(p["cc_max"] for p in parts.values())
    t["cc_mean"] = round(t["cc_sum"] / t["functions"], 2)
    return t


def main():
    up = {f: measure(UP / f, n) for f, n in UPSTREAM.items()}
    infra = {f: measure(UP / f, n) for f, n in INFRA.items()}
    core = {p.name: measure(p, None) for p in sorted(OURS.glob("*.py"))}
    compat = {p.name: measure(p, None) for p in sorted((OURS / "compat").glob("*.py"))}
    import subprocess
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], cwd=root, capture_output=True,
                                text=True).stdout.strip())
    out = {"commit": commit, "src_dirty": dirty, "upstream_ref": "v2.1.0", "upstream_matched": {"files": up, "total": total(up)},
           "upstream_axes_infrastructure": {"files": infra, "total": total(infra)},
           "sindy_core": {"files": core, "total": total(core)},
           "sindy_compat": {"files": compat, "total": total(compat)}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
