import optuna
import logging
import pandas as pd
from mlforecast import MLForecast
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error

from .config import ForecastConfig
from .features import build_lag_transforms

logger = logging.getLogger(__name__)


class HyperparameterTuner:
    def __init__(self, df: pd.DataFrame, config: ForecastConfig):
        self.df = df
        self.config = config
        self.transforms = build_lag_transforms(self.config.lag_transforms)

    def objective(self, trial):
        # 1. Suggest Params
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 100),
            "max_depth": trial.suggest_int("max_depth", 5, 15),
            "verbosity": -1,
            "random_state": 42,
        }

        # 2. Build & Validate
        mlf = MLForecast(
            models=[LGBMRegressor(**params)],
            freq=self.config.freq,
            lags=self.config.lags,
            lag_transforms=self.transforms,
        )

        cv_results = mlf.cross_validation(
            self.df,
            n_windows=self.config.tuning.cv_folds,
            h=self.config.horizon,
            step_size=self.config.horizon,
        )

        rmse = mean_squared_error(
            cv_results["y"], cv_results["LGBMRegressor"], squared=False
        )
        return rmse

    def run(self) -> dict:
        if not self.config.tuning.enabled:
            return self.config.lgbm_params

        logger.info(
            f"Starting Phase 3: Tuning ({self.config.tuning.n_trials} trials)..."
        )
        study = optuna.create_study(direction="minimize")
        study.optimize(self.objective, n_trials=self.config.tuning.n_trials)
        logger.info(f"Best Params found: {study.best_params}")
        return study.best_params
