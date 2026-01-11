from typing import Protocol, runtime_checkable
import pandas as pd


@runtime_checkable
class Forecaster(Protocol):
    """
    Protocol defining the behavior of a Forecasting Engine.

    Any class that implements a 'forecast' method matching this signature
    is automatically considered a valid Forecaster, even without inheriting from this class.
    """

    def forecast(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generates forecasts for the given horizon.

        Args:
            df: Nixtla-formatted DataFrame (ds, unique_id, y).

        Returns:
            pd.DataFrame: Forecast results including 'ds', 'unique_id', and model columns.
        """
        ...
