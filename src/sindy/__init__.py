"""sindy: sparse identification of nonlinear dynamics (NumPy/SciPy).

    import sindy
    model = sindy.fit(X, dt=0.01)
    print(model.equations())
    future = model.forecast(x0, steps=100)
"""
from .controls import ControlRangeError
from .controls import interpolate as interpolate_control
from .differentiation import (FiniteDifference, SavitzkyGolay, SmoothedFiniteDifference,
                              finite_difference)
from .io import load, save
from .libraries import Custom, Fourier, FunctionLibrary, Polynomial, Subset, Tensor, parameterized
from .model import DiscreteSINDy, FitStatus, NotFittedError, SINDy, fit, r2_score, rmse
from .pde import Grid, PDELibrary, to_canonical
from .optimizers import (SR3, STLSQ, ConstrainedSR3, ConvergenceWarning, Lasso, SolverStatus,
                         reorder_constraints)
from .ensemble import Ensemble
from .simulate import BatchForecast, Forecast, RolloutStatus, simulate
from .weak import WeakPDELibrary
from .forecasting import (BatchContextForecast, ContextForecast, DirectForecaster, HistoryModel,
                          forecast)
from . import baselines, forecasting  # public modules: forecasting baselines, delay windows
from . import ensemble, pde, weak  # public modules: ensembles, spatial derivatives, test functions
from . import select  # validation-based model selection (sindy.select)

__version__ = "0.2.0.dev0"

__all__ = [
    "ControlRangeError",
    "SINDy", "DiscreteSINDy", "fit", "load", "save", "simulate",
    "Polynomial", "Fourier", "Custom", "FunctionLibrary", "Tensor", "Subset", "parameterized",
    "STLSQ", "SR3", "Lasso", "ConstrainedSR3", "Ensemble", "reorder_constraints",
    "FiniteDifference", "SmoothedFiniteDifference", "SavitzkyGolay", "finite_difference",
    "interpolate_control",
    "Grid", "PDELibrary", "WeakPDELibrary", "to_canonical", "pde", "weak", "ensemble", "select",
    "Forecast", "BatchForecast", "FitStatus", "SolverStatus", "RolloutStatus", "NotFittedError",
    "ConvergenceWarning", "r2_score", "rmse", "__version__",
    "HistoryModel", "DirectForecaster", "forecast", "ContextForecast", "BatchContextForecast",
    "baselines", "forecasting",
]
