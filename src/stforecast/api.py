from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from .data import load_data
from .pipeline import run_full_pipeline
from .exceptions import ForecastError
from .logging_config import setup_logging


# Use lifespan to ensure logging works with Uvicorn
@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(level="INFO")
    yield


app = FastAPI(title="Scrub Typhus Forecast API", lifespan=lifespan)


@app.exception_handler(ForecastError)
async def forecast_error_handler(_, exc: ForecastError):
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/forecast")
def forecast(horizon: int = 6):
    # In production, this path should be injected via ENV variables
    df = load_data("data/scrub_typhus.csv")

    results = run_full_pipeline(df)

    results["ds"] = results["ds"].astype(str)
    return results.to_dict(orient="records")
