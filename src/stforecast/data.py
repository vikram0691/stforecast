import pandas as pd
import pandera as pa
from pathlib import Path
from pandera.typing import DataFrame, Series
from .exceptions import DataValidationError


# Strict Schema (Same as before)
class ScrubTyphusSchema(pa.SchemaModel):
    time_stamp: Series[pd.DatetimeTZDtype] = pa.Field(coerce=True)
    case_count: Series[float] = pa.Field(ge=0, coerce=True)
    rainfall: Series[float] = pa.Field(nullable=True, coerce=True)
    humidity: Series[float] = pa.Field(nullable=True, coerce=True)
    temperature: Series[float] = pa.Field(nullable=True, coerce=True)

    class Config:
        strict = False


def clean_raw_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Internal logic to clean raw messy CSV data."""
    df.columns = [c.strip().lower() for c in df.columns]

    # Complex Inference Logic (Phase 0)
    df["time_stamp"] = pd.to_datetime(df["time_stamp"], dayfirst=True)

    agg_dict = {"case_count": "sum"}
    for col in ["rainfall", "humidity", "temperature"]:
        if col in df.columns:
            # Handle mixed types (e.g., string "10.5" vs float 10.5)
            df[col] = pd.to_numeric(df[col], errors="coerce")
            agg_dict[col] = "mean"

    df = df.groupby("time_stamp").agg(agg_dict).reset_index()

    df = df.set_index("time_stamp").asfreq("MS")
    df["case_count"] = df["case_count"].fillna(0)
    df = df.ffill()
    return df.reset_index()


def load_data(path: str) -> pd.DataFrame:
    """Smart loader that handles both Raw CSV and Processed Parquet."""
    try:
        file_path = Path(path)

        if file_path.suffix == ".parquet":
            # FAST PATH: Load already cleaned data
            # Parquet preserves types, so we skip the cleaning logic!
            df = pd.read_parquet(file_path)
        else:
            # SLOW PATH: Load raw CSV and run inference
            df = pd.read_csv(file_path)
            df = clean_raw_csv(df)

        # Always validate schema just to be safe
        ScrubTyphusSchema.validate(df)
        return df

    except Exception as e:
        raise DataValidationError(f"Data pipeline failed: {str(e)}") from e
