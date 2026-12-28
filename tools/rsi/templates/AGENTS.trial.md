# Agent instructions (trial workspace)

This directory is a Python package (`sindy`, NumPy/SciPy only, float64) under study.
The task statement in your prompt is the authority; these are the package rules.

- Package code lives in `src/sindy/`. Only changes under `src/sindy/` are submitted.
- Do not edit `tests/`, `pytest.ini`, `pyproject.toml`, `sindy-bench/`, `docs/contracts/API_v1.json`,
  `AGENTS.md` or `CLAUDE.md`. Do not add dependencies. There is no network access.
- Never import PySINDy. The public API is frozen (`tests/sindy/test_api_frozen.py`).
- Run the tests with `python -m pytest -q tests/sindy tests/docs -m "not standard and not slow and not reference and not gpu"`
  (Quick) or with `-m "not slow and not reference and not gpu"` (Standard).
- Some files mention paths that are not present here (research records, benchmark tools). They
  are not available in this workspace and are not needed for the task.
- Guidance on how to work: `../workflow/strategy.md` and `../workflow/guides/`.
