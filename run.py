import argparse
import json
import logging
import time
from pathlib import Path
from io import StringIO
import sys

import numpy as np
import pandas as pd
import yaml


SUCCESS = "success"
ERROR = "error"


def parse_arguments():
    """
    Parse command line arguments.
    """

    parser = argparse.ArgumentParser(
        description="MLOps Batch Processing Pipeline"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input CSV file"
    )

    parser.add_argument(
        "--config",
        required=True,
        help="Configuration YAML file"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output metrics JSON"
    )

    parser.add_argument(
        "--log-file",
        required=True,
        help="Log file"
    )

    return parser.parse_args()


def setup_logging(log_file):
    """
    Configure logging.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w"),
            logging.StreamHandler()
        ]
    )


def load_config(config_path):
    """
    Load YAML configuration.
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file '{config_path}' not found."
        )

    with config_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    return config


def validate_config(config):
    """
    Validate config file.
    """

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure.")

    required = [
        "seed",
        "window",
        "version"
    ]

    for key in required:

        if key not in config:
            raise ValueError(
                f"Missing config field '{key}'."
            )

    if not isinstance(config["seed"], int):
        raise ValueError(
            "Seed must be integer."
        )

    if not isinstance(config["window"], int):
        raise ValueError(
            "Window must be integer."
        )

    if config["window"] <= 0:
        raise ValueError(
            "Window must be positive."
        )

    logging.info("Configuration loaded successfully.")

# ---------------------------------------------
# Dataset
# ---------------------------------------------
def load_dataset(input_path):
    """
    Load dataset.

    Supports:
    - Normal CSV
    - CSV where every line is enclosed in quotes
      (company provided format)
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file '{input_path}' not found."
        )

    try:

        # Read file
        with input_path.open(
            "r",
            encoding="utf-8-sig"
        ) as file:

            lines = file.readlines()

        if len(lines) == 0:
            raise ValueError("CSV file is empty.")

        # Remove quotes around every line
        cleaned_lines = []

        for line in lines:

            line = line.strip()

            if line.startswith('"') and line.endswith('"'):
                line = line[1:-1]

            cleaned_lines.append(line)

        csv_text = "\n".join(cleaned_lines)

        # Read cleaned csv
        df = pd.read_csv(
            StringIO(csv_text)
        )

        # Normalize column names
        df.columns = (
            df.columns
            .str.strip()
            .str.lower()
        )

        logging.info(
            "Dataset loaded successfully."
        )

        logging.info(
            f"Columns : {list(df.columns)}"
        )

        return df

    except pd.errors.EmptyDataError:
        raise ValueError(
            "CSV file is empty."
        )

    except pd.errors.ParserError:
        raise ValueError(
            "Invalid CSV format."
        )


# ---------------------------------------------
# Dataset Validation
# ---------------------------------------------
def validate_dataset(df, window):
    """
    Validate dataset.
    """

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    required_columns = [
        "close"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Required column '{column}' is missing."
            )

    # Convert close column to numeric
    df["close"] = pd.to_numeric(
        df["close"],
        errors="coerce"
    )

    # Remove invalid rows
    df = df.dropna(
        subset=["close"]
    )

    if len(df) == 0:
        raise ValueError(
            "No valid close values found."
        )

    if window > len(df):
        raise ValueError(
            "Window size is larger than dataset."
        )

    logging.info(
        f"Rows Loaded : {len(df)}"
    )

    logging.info(
        "Dataset validated successfully."
    )

    return df

# ---------------------------------------------
# Processing
# ---------------------------------------------
def compute_rolling_mean(df, window):
    """
    Compute rolling mean using the configured window.
    """

    logging.info("Computing rolling mean.")

    df["rolling_mean"] = (
        df["close"]
        .rolling(window=window)
        .mean()
    )

    logging.info("Rolling mean computed successfully.")

    return df


# ---------------------------------------------
# Signal Generation
# ---------------------------------------------
def generate_signal(df):
    """
    Generate binary trading signals.

    Signal = 1 if close > rolling_mean
    Signal = 0 otherwise

    First (window-1) rows have NaN rolling mean.
    Their signal is set to 0.
    """

    logging.info("Generating trading signals.")

    df["signal"] = 0

    valid_rows = df["rolling_mean"].notna()

    df.loc[valid_rows, "signal"] = (
        df.loc[valid_rows, "close"]
        >
        df.loc[valid_rows, "rolling_mean"]
    ).astype(int)

    logging.info("Trading signals generated successfully.")

    return df


# ---------------------------------------------
# Metrics
# ---------------------------------------------
def success_metrics(config, rows, signal_rate, latency):
    """
    Build success metrics dictionary.
    """

    return {
        "version": config["version"],
        "rows_processed": rows,
        "metric": "signal_rate",
        "value": round(float(signal_rate), 4),
        "latency_ms": int(latency),
        "seed": config["seed"],
        "status": SUCCESS
    }


def error_metrics(version, message):
    """
    Build error metrics dictionary.
    """

    return {
        "version": version,
        "status": ERROR,
        "error_message": message
    }


def calculate_metrics(df, config, latency):
    """
    Calculate all required metrics.
    """

    logging.info("Calculating metrics.")

    rows_processed = len(df)

    signal_rate = float(df["signal"].mean())

    metrics = success_metrics(
        config=config,
        rows=rows_processed,
        signal_rate=signal_rate,
        latency=latency
    )

    logging.info(f"Rows Processed : {rows_processed}")
    logging.info(f"Signal Rate : {signal_rate:.4f}")
    logging.info(f"Latency : {latency:.2f} ms")

    return metrics


# ---------------------------------------------
# Output
# ---------------------------------------------
def write_metrics(metrics, output_path):
    """
    Save metrics to JSON file.
    """

    output_path = Path(output_path)

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    logging.info(
        f"Metrics saved to {output_path}"
    )


# ---------------------------------------------
# Optional
# ---------------------------------------------
def save_processed_dataset(df):
    """
    Save processed dataset for debugging.
    """

    df.to_csv(
        "processed_data.csv",
        index=False
    )

    logging.info(
        "Processed dataset saved."
    )

# ---------------------------------------------
# Main
# ---------------------------------------------
def main():

    args = parse_arguments()

    setup_logging(args.log_file)

    logging.info("=" * 60)
    logging.info("Job Started")

    start_time = time.perf_counter()

    version = "v1"

    try:

        # -------------------------------------
        # Load Config
        # -------------------------------------
        config = load_config(args.config)

        validate_config(config)

        version = config["version"]

        np.random.seed(config["seed"])

        logging.info(
            f"Seed={config['seed']} | "
            f"Window={config['window']} | "
            f"Version={config['version']}"
        )

        # -------------------------------------
        # Load Dataset
        # -------------------------------------
        df = load_dataset(args.input)

        df = validate_dataset(
            df,
            config["window"]
        )

        # -------------------------------------
        # Processing
        # -------------------------------------
        df = compute_rolling_mean(
            df,
            config["window"]
        )

        df = generate_signal(df)

        # Optional
        # Uncomment if you want to save the
        # processed dataset.
        #
        # save_processed_dataset(df)

        # -------------------------------------
        # Timing
        # -------------------------------------
        end_time = time.perf_counter()

        latency = (
            end_time - start_time
        ) * 1000

        # -------------------------------------
        # Metrics
        # -------------------------------------
        metrics = calculate_metrics(
            df,
            config,
            latency
        )

        # -------------------------------------
        # Save Metrics
        # -------------------------------------
        write_metrics(
            metrics,
            args.output
        )

        logging.info("Job Completed Successfully")
        logging.info("=" * 60)

        # Print metrics to stdout
        print(
            json.dumps(
                metrics,
                indent=4
            )
        )

        sys.exit(0)

    except Exception as e:

        logging.exception("Job Failed")

        metrics = error_metrics(
            version,
            str(e)
        )

        try:
            write_metrics(
                metrics,
                args.output
            )
        except Exception:
            pass

        print(
            json.dumps(
                metrics,
                indent=4
            )
        )

        logging.info("=" * 60)

        sys.exit(1)


# ---------------------------------------------
# Entry Point
# ---------------------------------------------
if __name__ == "__main__":
    main()