"""Tutorial 04: validation-based selection for discovery (objective="discovery").

Run: PYTHONPATH=src python docs/tutorials/04_discovery_selection.py

A lightly damped oscillator  x' = v,  v' = -x - 0.05 v  has a weak damping term (0.05) below
the default STLSQ threshold (0.1), so the default fit misses it. `autotune=True` builds a
candidate pool from the training data (threshold grid scaled to the data, differentiation,
library degree), scores every candidate on validation data only by its simulation error
(the candidate is simulated from validation states for 10, 25 and 50 steps and compared with
the validation data), and picks the simplest candidate within one standard error of the best
(1-SE rule; with a single validation unit, a frozen 5 % tolerance). The report is
`model.selection`.

Section 3 uses one noisy trajectory (1 % noise). Simulation error keeps the weak damping term
there. The earlier default criterion, the error of the fitted derivatives (still available as
`tuning=sindy.select.Options(criterion="derivative")`), drops it: on noisy data its loss
includes the noise floor of the reference derivative, and the tolerance then hides the cost of
dropping a weak term (docs/guide/selection.md, "noise floor caveat").
"""
import numpy as np
from scipy.integrate import solve_ivp

import sindy

C, dt = 0.05, 0.02


def traj(x0, n):
    t = dt * np.arange(n)
    f = lambda _, s: [s[1], -s[0] - C * s[1]]
    return solve_ivp(f, (0, t[-1]), x0, t_eval=t, method="DOP853", rtol=1e-12, atol=1e-12).y.T


train = [traj(x0, 200) for x0 in ([1.0, 0.0], [0.0, 1.5])]
valid = [traj(x0, 200) for x0 in ([-1.0, 1.0], [2.0, 0.0], [0.5, -0.5])]
names = ["x", "v"]


def has_damping(model):
    return model.coefficients()[model.term_names.index("v"), names.index("v")] != 0


# 1. Default fit: the weak term is thresholded away.
default = sindy.fit(train, dt, state_names=names)
print("default fit (STLSQ threshold 0.1):")
print(default)

# 2. Discovery selection with explicit validation trajectories (3 independent units -> 1-SE).
#    Polynomial(degree=[1, 2]) narrows the library-degree axis of the pool (autotune default
#    1, 2, 3) to keep this tutorial fast; autotune=True makes every other setting "auto".
model = sindy.fit(train, dt, state_names=names, objective="discovery", autotune=True,
                  validation=valid, library=sindy.Polynomial(degree=[1, 2]))
print("\nselected (objective='discovery'):")
print(model.summary())

rep = model.selection
rows = sorted(rep.table, key=lambda r: (r["rollout"], r["n_terms"]))[:5]
print("\nfive best candidates by validation simulation error (model.selection.table);")
print("many are numerically tied; the rule takes the fewest terms, then the largest threshold:")
print(f"{'#':>4} {'terms':>5} {'threshold':>10} {'rollout':>9} {'derivative':>11}")
for r in rows:
    print(f"{r['index']:>4} {r['n_terms']:>5} {r['sparsity']:>10.4g} {r['rollout']:>9.3g} "
          f"{r['derivative']:>11.3g}")
cfg = rep.chosen_config
print(f"chosen #{rep.chosen}: library degree {cfg['library']['degree']}, "
      f"threshold {cfg['optimizer']['threshold']:.4g}, differentiation {cfg['differentiation']}")
print(f"rule {rep.rule}: bound {rep.selection['bound']:.3g}, {rep.n_fits} fits, "
      f"{rep.wall_time:.2f} s")

# 3. Noisy data: one trajectory with 1 % noise, internal chronological split.
rng = np.random.default_rng(0)
x = traj([1.0, 0.0], 800)
x_noisy = x + 0.01 * x.std(axis=0) * rng.standard_normal(x.shape)
noisy = sindy.fit(x_noisy, dt, state_names=names, objective="discovery", autotune=True,
                  library=sindy.Polynomial(degree=[1, 2]))
print(f"\n1 % noise, simulation error, rule {noisy.selection.rule}: {noisy.equations()}  "
      f"-> damping term kept: {has_damping(noisy)}")
# The derivative-error criterion on the same data (warns that the two criteria disagree).
noisy_deriv = sindy.fit(x_noisy, dt, state_names=names, objective="discovery", autotune=True,
                        library=sindy.Polynomial(degree=[1, 2]),
                        tuning=sindy.select.Options(criterion="derivative"))
print(f"1 % noise, derivative error, rule {noisy_deriv.selection.rule}: "
      f"{noisy_deriv.equations()}  -> damping term kept: {has_damping(noisy_deriv)}")

# 4. Checks.
coef = model.coefficients()
true = np.zeros_like(coef)
true[model.term_names.index("v"), 0] = 1.0
true[model.term_names.index("x"), 1] = -1.0
true[model.term_names.index("v"), 1] = -C
assert not has_damping(default)                             # default misses the 0.05 term
np.testing.assert_array_equal(coef != 0, true != 0)         # exact support
assert np.abs(coef - true).max() < 1e-4
assert rep.rule == "1se" and rep.objective == "discovery" and not rep.fallback
assert rep.criterion == "rollout"
assert "selection: objective=discovery, criterion=simulation error" in model.summary()
assert has_damping(noisy)                                   # simulation error keeps the term
d = noisy.coefficients()[noisy.term_names.index("v"), names.index("v")]
assert abs(d + C) < 0.01, d
assert noisy_deriv.selection.criterion == "derivative"
assert not has_damping(noisy_deriv)                         # derivative error drops it
assert noisy_deriv.selection.checks                         # and says the criteria disagree
print("04_discovery_selection: all checks passed")
