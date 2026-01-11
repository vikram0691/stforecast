from typing import List, Dict, Any
from pydantic import BaseModel, Field


class TuningConfig(BaseModel):
    """Configuration for Phase 3: Hyperparameter Tuning."""

    enabled: bool = False
    n_trials: int = 20
    cv_folds: int = 3


class ModelConfig(BaseModel):
    """Configuration for individual Statistical Models."""

    name: str
    class_name: str
    params: Dict[str, Any] = Field(default_factory=dict)


class ForecastConfig(BaseModel):
    # --- Data Settings ---
    freq: str = "MS"
    horizon: int = 6
    target_col: str = "case_count"
    time_col: str = "time_stamp"

    # Pydantic v2 Fix: Use default_factory for mutable lists
    exog_cols: List[str] = Field(
        default_factory=lambda: ["rainfall", "humidity", "temperature"]
    )

    # --- Phase 2: Feature Engineering Settings ---
    lags: List[int] = Field(default_factory=lambda: [1, 2, 3, 12])

    # Maps lag periods to transformation functions defined in features.py
    lag_transforms: Dict[int, List[str]] = Field(
        default_factory=lambda: {
            1: ["rolling_mean_3", "rolling_max_3"],
            12: ["rolling_mean_3"],
        }
    )

    # --- Phase 3: Tuning Settings ---
    tuning: TuningConfig = Field(default_factory=TuningConfig)

    # --- Model Settings ---
    season_length: int = 12
    n_jobs: int = -1

    # Statistical Models to run
    stat_models: List[ModelConfig] = Field(
        default_factory=lambda: [
            ModelConfig(name="Naive", class_name="Naive"),
            ModelConfig(
                name="SeasonalNaive",
                class_name="SeasonalNaive",
                params={"season_length": 12},
            ),
            ModelConfig(
                name="AutoETS", class_name="AutoETS", params={"season_length": 12}
            ),
            ModelConfig(
                name="AutoARIMA", class_name="AutoARIMA", params={"season_length": 12}
            ),
        ]
    )

    # Default LightGBM params (overwritten if tuning is enabled)
    lgbm_params: Dict[str, Any] = Field(
        default_factory=lambda: {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "random_state": 42,
            "verbosity": -1,
        }
    )
