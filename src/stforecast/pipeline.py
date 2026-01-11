import pandas as pd
from typing import List
from .config import ForecastConfig
from .models.statistical import StatisticalEngine
from .models.ml import MLEngine
from .tuning import HyperparameterTuner
from .models.interface import Forecaster  # Used for Type Hinting only


def prepare_nixtla(df: pd.DataFrame, config: ForecastConfig) -> pd.DataFrame:
    cols = [config.time_col, config.target_col] + config.exog_cols
    valid_cols = [c for c in cols if c in df.columns]

    out = df[valid_cols].copy()
    out["unique_id"] = "scrub_typhus"
    return out.rename(columns={config.time_col: "ds", config.target_col: "y"})


def run_full_pipeline(df: pd.DataFrame, config: ForecastConfig = None) -> pd.DataFrame:
    if config is None:
        config = ForecastConfig()

    nixtla_df = prepare_nixtla(df, config)

    # We can perform an explicit check if we want, thanks to @runtime_checkable
    # but normally we trust the structure.

    # 1. Phase 1: Statistical Baselines
    stat_engine = StatisticalEngine(config)
    # Check compliance (Optional debugging step)
    assert isinstance(stat_engine, Forecaster), "StatisticalEngine violates protocol!"
    stat_results = stat_engine.forecast(nixtla_df)

    # 2. Phase 3: Tuning
    tuner = HyperparameterTuner(nixtla_df, config)
    best_ml_params = tuner.run()

    # 3. Phase 2: ML Forecast
    ml_engine = MLEngine(config, best_params=best_ml_params)
    ml_results = ml_engine.forecast(nixtla_df)

    # 4. Merge
    if not stat_results.empty and not ml_results.empty:
        final_df = pd.merge(
            stat_results, ml_results, on=["unique_id", "ds"], how="left"
        )
    else:
        final_df = ml_results if not ml_results.empty else stat_results

    return final_df
