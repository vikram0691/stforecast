import logging
import pandas as pd
from mlforecast import MLForecast
from lightgbm import LGBMRegressor
from ..config import ForecastConfig
from ..features import build_lag_transforms
from ..exceptions import ModelTrainingError

logger = logging.getLogger(__name__)


# No inheritance needed here either.
class MLEngine:
    def __init__(self, config: ForecastConfig, best_params: dict = None):
        self.config = config
        self.params = best_params if best_params else config.lgbm_params

    def forecast(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            logger.info("Running ML Engine (LightGBM)...")
            transforms = build_lag_transforms(self.config.lag_transforms)

            mlf = MLForecast(
                models=[LGBMRegressor(**self.params)],
                freq=self.config.freq,
                lags=self.config.lags,
                lag_transforms=transforms,
                date_features=["month"],
            )

            mlf.fit(df, id_col="unique_id", time_col="ds", target_col="y")
            return mlf.predict(self.config.horizon)

        except Exception as e:
            logger.exception("ML Engine failed")
            raise ModelTrainingError("ML forecasting failed") from e
