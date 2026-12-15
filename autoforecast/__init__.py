"""autoforecast: explainable automatic time-series forecasting."""
__version__ = "0.1.0"

from .config import Config
from .forecaster import AutoForecaster, Result

__all__ = ["AutoForecaster", "Config", "Result", "__version__"]
