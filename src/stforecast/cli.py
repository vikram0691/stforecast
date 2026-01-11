import typer
from pathlib import Path
from .data import load_data
from .pipeline import run_full_pipeline
from .config import ForecastConfig
from .exceptions import ForecastError
from .logging_config import setup_logging

app = typer.Typer(help="Scrub Typhus Forecasting CLI")


def _setup():
    setup_logging(level="INFO")


# --- Command 1: Inspect (Phase 0 Only) ---
@app.command()
def inspect(
    data_path: str,
    export: str = typer.Option(None, help="Path to save cleaned Parquet file"),
):
    """
    [Debug] Loads and validates data types. Optional export to Parquet.
    """
    _setup()
    try:
        typer.echo(f"🔍 Inspecting: {data_path}")
        df = load_data(data_path)

        typer.secho("✅ Data Validated.", fg=typer.colors.GREEN)
        typer.echo(f"Rows: {len(df)}")
        typer.echo(f"Types:\n{df.dtypes}")

        if export:
            if not export.endswith(".parquet"):
                export += ".parquet"
            df.to_parquet(export, index=False)
            typer.secho(f"💾 Cleaned state saved to: {export}", fg=typer.colors.BLUE)

    except ForecastError as e:
        typer.secho(f"❌ Error: {str(e)}", fg=typer.colors.RED)
        raise typer.Exit(1)


# --- Command 2: Forecast (Phase 1-3 from Clean Data) ---
@app.command()
def forecast(
    data_path: str,
    horizon: int = 6,
    tune: bool = False,
    trials: int = 20,
    out: str = "forecast_results.csv",
):
    """
    [Model] Runs forecasting on an input file (Parquet recommended).
    """
    _setup()
    try:
        typer.echo(f"🚀 Loading data from {data_path}...")
        df = load_data(data_path)

        config = ForecastConfig(horizon=horizon)
        config.tuning.enabled = tune
        config.tuning.n_trials = trials

        results = run_full_pipeline(df, config)

        results.to_csv(out, index=False)
        typer.secho(f"✅ Forecast saved to {out}", fg=typer.colors.GREEN)

    except ForecastError as e:
        typer.secho(f"❌ Pipeline Error: {str(e)}", fg=typer.colors.RED)
        raise typer.Exit(1)


# --- Command 3: Complete Workflow (End-to-End) ---
@app.command()
def run_all(
    input_csv: str,
    horizon: int = 6,
    tune: bool = False,
    trials: int = 20,
    save_clean: str = typer.Option(
        None, help="Optional path to save intermediate cleaned data"
    ),
    out: str = "forecast_results.csv",
):
    """
    [Production] Runs the COMPLETE workflow: Raw CSV -> Clean -> Tune -> Forecast.
    """
    _setup()
    try:
        typer.secho("🔄 STARTING COMPLETE WORKFLOW", fg=typer.colors.BLUE, bold=True)

        # 1. Phase 0: Load & Clean
        typer.echo(f"1️⃣  Loading and Cleaning {input_csv}...")
        df = load_data(input_csv)
        typer.echo(f"    Data Shape: {df.shape}")

        # Optional: Save the artifact for auditing
        if save_clean:
            if not save_clean.endswith(".parquet"):
                save_clean += ".parquet"
            df.to_parquet(save_clean, index=False)
            typer.echo(f"    💾 Intermediate clean data saved to {save_clean}")

        # 2. Configure
        config = ForecastConfig(horizon=horizon)
        config.tuning.enabled = tune
        config.tuning.n_trials = trials

        # 3. Phase 1-3: Run Pipeline
        typer.echo("2️⃣  Running Forecasting Engines...")
        results = run_full_pipeline(df, config)

        # 4. Save Final Output
        results.to_csv(out, index=False)
        typer.secho(
            f"✅ Workflow Finished! Results saved to {out}",
            fg=typer.colors.GREEN,
            bold=True,
        )

    except ForecastError as e:
        typer.secho(f"❌ Workflow Failed: {str(e)}", fg=typer.colors.RED)
        raise typer.Exit(1)
