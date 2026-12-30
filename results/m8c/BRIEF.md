# M8c first-time-user brief (shared by all example writers)

You are a scientist using the `sindy` Python package (SINDy: sparse identification of
nonlinear dynamics) for the first time. You are evaluating how easy it is to use.

## What you may and may not read
- ALLOWED: /home/mars/sindy/README.md, everything under /home/mars/sindy/docs/guide/,
  docs/tutorials/, docs/pde.md, docs/MIGRATION_v2.md, docs/EXCLUSIONS.md, the existing
  /home/mars/sindy/examples/*.py, and anything the installed package tells you at runtime:
  `help(...)`, docstrings, `dir(...)`, `repr`, warnings and error messages.
- FORBIDDEN: /home/mars/sindy/src/, tests/, sindy-bench/, research/, results/, harness/,
  docs/reviews/, docs/contracts/, and any site-packages source file of `sindy`
  (reading `inspect.getsource` counts as reading source). Never open /home/mars/sindy_private.
  If you only got something working by guessing, say so — that is a finding.

## How to run
- Python: /home/mars/.venvs/sindy-user/bin/python (package installed like a user would,
  plus matplotlib). Run from a scratch cwd, e.g. `cd /tmp/claude-1038/s/872701439633/scratchpad`.
- Use `matplotlib.use("Agg")`; save figures to /home/mars/sindy/examples/figures/<script_stem>*.png
  (create the directory if missing). Keep each script under ~60 s runtime; CPU only.
- Synthetic data only, generated in the script with fixed small seeds (0–99) and scipy's
  `solve_ivp` (or numpy) as ground truth. Do not use upstream PySINDy.

## What each example must be
- A standalone runnable script `/home/mars/sindy/examples/NN_name.py` with a 3–6 line module
  docstring saying what the scientist wants to achieve, in plain words.
- Minimal and readable. Prefer the most obvious public API the docs suggest.
- Put every line that calls or configures `sindy` between the marker comments
  `# [sindy]` and `# [/sindy]` (several blocks are fine). Data generation, metrics and
  plotting stay OUTSIDE the markers. This is how user-facing SINDy LOC will be counted.
- Scientifically meaningful: print the discovered equations and quantitative checks against
  ground truth (e.g. coefficient error, correct support yes/no, forecast RMSE / time until
  error exceeds a threshold). End with `assert`s on loose, honest acceptance thresholds so a
  regression would fail the script. Do not tune thresholds after the fact to make a bad
  result pass; if the result is bad, keep the honest assert out, print the numbers, and
  report it as a finding.
- At least one figure comparing prediction with ground truth.
- Do NOT modify anything outside examples/ (no package, doc or test edits). Do not fix
  the package. Do not commit; the lead commits.

## Usability log (your main deliverable besides the scripts)
Write /home/mars/sindy/examples/.m8c_notes/<NN>.md for each example with:
1. Final run output summary (key numbers) and runtime.
2. Every friction point, in the order you hit it: what you tried, what happened (quote
   error/warning text), how you found the fix (which doc, help(), or guessing), and minutes
   lost if notable.
3. Documentation gaps; unnecessary complexity; missing functionality; behaviour that is
   unintuitive or could silently mislead a scientist.
4. Suggested improvements, each tagged P0 (blocks or misleads), P1 (significant friction),
   P2 (polish).
Be concrete and honest; do not pad. Distinguish what you verified from what you suspect.
