"""sindy: sparse identification of nonlinear dynamics (NumPy/SciPy).

    import sindy
    model = sindy.fit(X, dt=0.01)
    print(model.equations())
    future = model.forecast(x0, steps=100)
"""
from .differentiation import FiniteDifference, SmoothedFiniteDifference, finite_difference
from .io import load, save
from .libraries import Custom, Fourier, FunctionLibrary, Polynomial
from .model import FitStatus, NotFittedError, SINDy, fit, r2_score, rmse
from .optimizers import SR3, STLSQ, ConvergenceWarning, Lasso, SolverStatus
from .simulate import Forecast, RolloutStatus, simulate

__version__ = "0.1.0.dev0"

__all__ = [
    "SINDy", "fit", "load", "save", "simulate",
    "Polynomial", "Fourier", "Custom", "FunctionLibrary",
    "STLSQ", "SR3", "Lasso",
    "FiniteDifference", "SmoothedFiniteDifference", "finite_difference",
    "Forecast", "FitStatus", "SolverStatus", "RolloutStatus", "NotFittedError", "ConvergenceWarning",
    "r2_score", "rmse", "__version__",
]
