"""sindy: sparse identification of nonlinear dynamics (NumPy/SciPy).

    import sindy
    model = sindy.fit(X, t)                 # t: time step or sample times
    print(model)                            # the identified equations
    model(X)                                # the learned right-hand side on X
    model.simulate(x0, t)                   # from an initial condition (row 0 = x0)
    model.forecast(steps=100)               # continue the fitted trajectories
"""
import warnings as _warnings

from .differentiation import FiniteDifference, SavitzkyGolay, SmoothedFiniteDifference
from .io import load, save
from .libraries import Custom, Fourier, Polynomial
from .model import NotFittedError, SINDy, fit
from .pde import Grid, PDELibrary
from .optimizers import SR3, STLSQ, ConstrainedSR3, ConvergenceWarning, Lasso
from .ensemble import Ensemble
from .weak import WeakPDELibrary
from . import forecasting, pde, select  # documented submodules
from . import baselines, ensemble, weak  # v1 public modules, kept importable as attributes

__version__ = "0.3.0.dev0"

__all__ = [
    "fit", "save", "load", "SINDy",
    "Polynomial", "Fourier", "Custom", "PDELibrary", "WeakPDELibrary",
    "STLSQ", "SR3", "ConstrainedSR3", "Lasso", "Ensemble",
    "FiniteDifference", "SmoothedFiniteDifference", "SavitzkyGolay",
    "Grid", "NotFittedError", "ConvergenceWarning",
    "select", "forecasting", "pde", "__version__",
]

# API v1 top-level names: still importable for one release, with a FutureWarning naming the
# new home (docs/MIGRATION_v2.md).
_V1 = {
    "DiscreteSINDy": ("model", "DiscreteSINDy", "sindy.fit(x, discrete=True)"),
    "HistoryModel": ("forecasting", "HistoryModel", "sindy.fit(x, t, lags=L)"),
    "forecast": ("forecasting", "forecast",
                 "sindy.fit(context, t).forecast(steps=...) (tuned: autotune=True)"),
    "ContextForecast": ("forecasting", "ContextForecast", "sindy.forecasting.ContextForecast"),
    "BatchContextForecast": ("forecasting", "BatchContextForecast",
                             "sindy.forecasting.BatchContextForecast"),
    "DirectForecaster": ("forecasting", "DirectForecaster", "sindy.forecasting.DirectForecaster"),
    "Forecast": ("simulate", "Forecast", "the result of model.simulate / model.forecast"),
    "BatchForecast": ("simulate", "BatchForecast", "the result of model.simulate / forecast"),
    "RolloutStatus": ("simulate", "RolloutStatus", "result.status"),
    "FitStatus": ("model", "FitStatus", "model.status"),
    "SolverStatus": ("optimizers", "SolverStatus", "model.status.solver"),
    "FunctionLibrary": ("libraries", "FunctionLibrary", "sindy.Custom"),
    "Tensor": ("libraries", "Tensor", "library_a * library_b"),
    "Subset": ("libraries", "Subset", "library.on(variables)"),
    "parameterized": ("libraries", "parameterized", "sindy.libraries.parameterized"),
    "reorder_constraints": ("optimizers", "reorder_constraints",
                            "sindy.optimizers.reorder_constraints"),
    "finite_difference": ("differentiation", "finite_difference",
                          "sindy.differentiation.finite_difference"),
    "interpolate_control": ("controls", "interpolate", "sindy.controls.interpolate"),
    "ControlRangeError": ("controls", "ControlRangeError", "sindy.controls.ControlRangeError"),
    "to_canonical": ("pde", "to_canonical", "sindy.pde.to_canonical"),
    "r2_score": ("model", "r2_score", "model.score(x, t)"),
    "rmse": ("model", "rmse", "model.simulation_error(x, t)"),
}


def __getattr__(name):
    if name in _V1:
        import importlib
        mod, attr, new = _V1[name]
        _warnings.warn(f"sindy.{name} is an API v1 name; use {new}", FutureWarning, stacklevel=2)
        return getattr(importlib.import_module(f"{__name__}.{mod}"), attr)
    raise AttributeError(f"module 'sindy' has no attribute {name!r}")
