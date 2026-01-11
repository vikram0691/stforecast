class ForecastError(Exception):
    """Base forecasting exception."""


class DataValidationError(ForecastError):
    pass


class ModelTrainingError(ForecastError):
    pass
