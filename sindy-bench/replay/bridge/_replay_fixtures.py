"""Test-data generators needed by upstream test/conftest.py fixtures (UTL-14, UTL-18 benchmark-only).

Written from the published model equations (Lorenz 1963 with the PySINDy 2.1.0 default
parameters sigma=10, beta=2.66667, rho=28; logistic map mu*x*(1-x)) with the same call
signatures, so the fixtures build the same inputs. Not candidate code and not upstream code:
tests that exercise these functions directly (test/utils/test_odes.py) are classified
`intentional exclusion`, never `unchanged pass`.
"""


def lorenz(t, x, sigma=10, beta=2.66667, rho=28):
    return [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]


def lorenz_control(t, x, u_fun, sigma=10, beta=2.66667, rho=28):
    u = u_fun(t)
    return [sigma * (x[1] - x[0]) + u[0, 0], x[0] * (rho - x[2]) - x[1],
            x[0] * x[1] - beta * x[2] - u[0, 1]]


def logistic_map(x, mu):
    return mu * x * (1 - x)


def logistic_map_control(x, mu, u):
    return mu * x * (1 - x) + u


def logistic_map_multicontrol(x, mu, u):
    return mu * x * (1 - x) + u[0] * u[1]
