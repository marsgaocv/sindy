# Strategy (original workflow, v1)

One task, one target axis, a fixed scientific objective. Work in small verified steps.

1. Read the task statement and the target scope. Identify one measurable bottleneck in the scope
   and write down a falsifiable hypothesis (what changes, why it helps the target axis, which
   protected behaviour it could break).
2. Reproduce the current behaviour first: run the Quick tests; measure the target yourself where
   that makes sense (e.g. `python ../workflow/tools/profile.py` for runtime).
3. Make the smallest change that tests the hypothesis. Keep unrelated changes out.
4. Re-run the Quick tests (and Standard before a submission). Check that results are unchanged in
   the sense of the equivalence rule in your prompt (support, coefficients, forecasts, status).
5. Submit only a change you believe passes every protected check. A rejected submission costs a
   submission and a session.
6. If a hypothesis fails, revert it and record why before trying the next one.

Never change what the package computes: public API, objectives, selection rules, defaults and
documented behaviour stay as they are.
