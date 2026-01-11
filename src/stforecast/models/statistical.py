import logging
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import Naive, SeasonalNaive, AutoARIMA, AutoETS
from ..config import ForecastConfig
from ..exceptions import ModelTrainingError

logger = logging.getLogger(__name__)


# No inheritance needed! Python checks the structure automatically.
class StatisticalEngine:
    REGISTRY = {
        "Naive": Naive,
        "SeasonalNaive": SeasonalNaive,
        "AutoETS": AutoETS,
        "AutoARIMA": AutoARIMA,
    }

    def __init__(self, config: ForecastConfig):
        self.config = config
        self.models = self._build_models()

    def _build_models(self):
        models = []
        for m_conf in self.config.stat_models:
            if m_conf.class_name in self.REGISTRY:
                cls = self.REGISTRY[m_conf.class_name]
                models.append(cls(**m_conf.params))
        return models

    def forecast(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.models:
            return pd.DataFrame()
        try:
            logger.info(f"Running Statistical Engine ({len(self.models)} models)...")
            sf = StatsForecast(
                models=self.models, freq=self.config.freq, n_jobs=self.config.n_jobs
            )
            return sf.forecast(df=df, h=self.config.horizon)
        except Exception as e:
            logger.exception("Statistical Engine failed")
            raise ModelTrainingError("Statistical forecasting failed") from e
