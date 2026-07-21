# MLOps Batch Processing Pipeline

## Overview

This project demonstrates a simple MLOps-style batch processing pipeline in Python.

The application:

- Loads configuration from a YAML file.
- Reads OHLCV data from a CSV file.
- Computes a rolling mean on the **close** column.
- Generates binary trading signals.
- Produces structured metrics in JSON format.
- Writes detailed execution logs.
- Supports deterministic execution using a configurable random seed.
- Can be executed locally or inside Docker.

---

## Project Structure

```
mlops-task/
│
├── run.py
├── config.yaml
├── data.csv
├── requirements.txt
├── Dockerfile
├── README.md
├── metrics.json
└── run.log
```

---

## Requirements

- Python 3.9+
- pandas
- numpy
- PyYAML

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Configuration

Example `config.yaml`

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Running Locally

Run the application using:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Output

The application generates:

- `metrics.json`
- `run.log`

Example `metrics.json`

```json
{
    "version": "v1",
    "rows_processed": 10000,
    "metric": "signal_rate",
    "value": 0.4989,
    "latency_ms": 71,
    "seed": 42,
    "status": "success"
}
```

---

## Logging

The application logs:

- Job start
- Configuration loading and validation
- Dataset loading
- Rolling mean computation
- Signal generation
- Metrics calculation
- Job completion
- Errors (if any)

Logs are stored in `run.log`.

---

## Docker

### Build Docker Image

```bash
docker build -t mlops-task .
```

### Run Docker Container

```bash
docker run --rm mlops-task
```

The application prints the final metrics JSON to the terminal and generates `metrics.json` and `run.log`.

---

## Error Handling

The application handles:

- Missing configuration file
- Missing dataset
- Empty CSV file
- Invalid CSV format
- Missing `close` column
- Invalid configuration
- Unexpected runtime errors

For every error, a valid `metrics.json` file is still generated with the error details.

---

## Author

Jyothendra M