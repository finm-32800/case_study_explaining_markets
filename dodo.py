"""Run or update the project. This file uses the `doit` Python package. It works
like a Makefile, but is Python-based.

`uv run doit` runs the research pipeline, in order:

1. pull: CRSP daily and I/B/E/S from WRDS, over the window committed in
   `src/settings.py` (PRICE_START_DATE to END_DATE).
2. build_events: one row per earnings announcement, with the competition's
   knowledge cutoff, effective day, outcome (car1) and surprise.
3. features: point-in-time features for every event, at every lag in the
   lag sweep.
4. backtest: the walk-forward of every model in `backtest.ARMS`, each run
   logged to MLflow (`_output/mlflow.db`).
5. train_production: the chosen recipe, fit on every event, written as
   `_output/model/model.json` with its manifest.
6. run_notebooks, run_pytest.

Two things are never default tasks:

- `uv run doit live_features`: the nightly job. It reads today's date and
  Compustat's latest prices, so it is not part of a reproducible build.
- Deploying. `doit` never deploys; see `serving/README.md`.
"""

import sys

sys.path.insert(1, "./src/")

from os import environ
from pathlib import Path

from doit.tools import config_changed

import pull_crsp
import pull_ibes
from settings import END_DATE, PRICE_START_DATE, START_DATE, config

DOIT_CONFIG = {
    "backend": "sqlite3",
    "dep_file": "./.doit-db.sqlite",
    "default_tasks": [
        "config",
        "pull",
        "build_events",
        "features",
        "backtest",
        "train_production",
        "run_notebooks",
        "run_pytest",
    ],
}

DATA_DIR = config("DATA_DIR")
OUTPUT_DIR = config("OUTPUT_DIR")
OS_TYPE = config("OS_TYPE")

environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"


# fmt: off
def jupyter_execute_notebook(notebook_path):
    return f"jupyter nbconvert --execute --to notebook --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return f"jupyter nbconvert --to html --output-dir={output_dir} {notebook_path}"
# fmt: on


def mv(from_path, to_path):
    from_path, to_path = Path(from_path), Path(to_path)
    to_path.mkdir(parents=True, exist_ok=True)
    return f"mv {from_path} {to_path}" if OS_TYPE == "nix" else f"move {from_path} {to_path}"


def task_config():
    """Create the data and output directories and record the pull window."""
    return {
        "actions": ["python ./src/settings.py"],
        "targets": [DATA_DIR, OUTPUT_DIR, DATA_DIR / "pull_window.txt"],
        "file_dep": ["./src/settings.py"],
        "uptodate": [config_changed({"price_start_date": PRICE_START_DATE,
                                     "start_date": START_DATE, "end_date": END_DATE})],
        "clean": [],
    }


def task_pull():
    """Pull CRSP daily and I/B/E/S from WRDS (needs WRDS_USERNAME in .env)."""
    for name, module in [("crsp", pull_crsp), ("ibes", pull_ibes)]:
        yield {
            "name": name,
            "actions": [f"python ./src/pull_{name}.py"],
            "targets": module.targets(),
            "file_dep": ["./src/settings.py", f"./src/pull_{name}.py", DATA_DIR / "pull_window.txt"],
            "verbosity": 2,
            "clean": [],
        }


def task_build_events():
    """The event table: timing, outcome and surprise of every announcement."""
    return {
        "actions": ["python ./src/build_events.py"],
        "targets": [DATA_DIR / "events.parquet", DATA_DIR / "trading_days.parquet"],
        "file_dep": ["./src/build_events.py", "./src/pull_crsp.py", "./src/pull_ibes.py",
                     *pull_crsp.targets(), *pull_ibes.targets()],
        "verbosity": 2,
        "clean": True,
    }


def task_features():
    """Point-in-time features at every lag of the sweep."""
    return {
        "actions": ["python ./src/features.py"],
        "targets": [DATA_DIR / "features.parquet"],
        "file_dep": ["./src/features.py", "./src/build_events.py", "./src/pull_crsp.py",
                     DATA_DIR / "events.parquet", DATA_DIR / "trading_days.parquet",
                     *pull_crsp.targets()],
        "verbosity": 2,
        "clean": True,
    }


def task_backtest():
    """Walk-forward backtest of every arm, logged to MLflow."""
    return {
        "actions": ["python ./src/backtest.py"],
        "targets": [OUTPUT_DIR / "backtest" / "quarterly.parquet",
                    OUTPUT_DIR / "backtest" / "summary.csv",
                    OUTPUT_DIR / "backtest" / "noise.csv",
                    OUTPUT_DIR / "backtest" / "run_info.json",
                    OUTPUT_DIR / "backtest" / "predictions.parquet"],
        "file_dep": ["./src/backtest.py", "./src/scoring.py", "./src/features.py",
                     "./src/build_events.py", DATA_DIR / "events.parquet",
                     DATA_DIR / "features.parquet"],
        "verbosity": 2,
        "clean": True,
    }


def task_train_production():
    """Fit the production recipe on every event; write the served artifact."""
    return {
        "actions": ["python ./src/train_production.py"],
        "targets": [OUTPUT_DIR / "model" / "model.json", OUTPUT_DIR / "model" / "manifest.json"],
        "file_dep": ["./src/train_production.py", "./src/backtest.py", "./src/features.py",
                     "./src/build_events.py", "./src/scoring.py",
                     DATA_DIR / "events.parquet", DATA_DIR / "features.parquet",
                     OUTPUT_DIR / "backtest" / "summary.csv",
                     OUTPUT_DIR / "backtest" / "run_info.json"],
        "verbosity": 2,
        "clean": True,
    }


def task_live_features():
    """The nightly job (not a default task): today's features from Compustat."""
    return {
        "actions": ["python ./src/build_live_features.py"],
        "file_dep": ["./src/build_live_features.py", "./src/features.py", "./src/build_events.py",
                     "./src/pull_crsp.py", DATA_DIR / "events.parquet"],
        "targets": [OUTPUT_DIR / "live" / "live_features.parquet"],
        "uptodate": [False],  # always runs: it is about today
        "verbosity": 2,
    }


# Everything a guide reads: the code it imports and the files it loads.
RESULTS = [
    "./src/figures.py",
    "./src/build_events.py",
    "./src/features.py",
    "./src/backtest.py",
    "./src/scoring.py",
    DATA_DIR / "events.parquet",
    DATA_DIR / "features.parquet",
    OUTPUT_DIR / "backtest" / "quarterly.parquet",
    OUTPUT_DIR / "backtest" / "summary.csv",
    OUTPUT_DIR / "backtest" / "noise.csv",
    OUTPUT_DIR / "model" / "model.json",
    OUTPUT_DIR / "model" / "manifest.json",
    OUTPUT_DIR / "mlflow.db",
]
notebook_tasks = {
    "01_the_competition_ipynb": {"path": "./src/01_the_competition_ipynb.py"},
    "02_point_in_time_features_ipynb": {"path": "./src/02_point_in_time_features_ipynb.py"},
    "03_tracking_and_updating_ipynb": {"path": "./src/03_tracking_and_updating_ipynb.py"},
}


def task_run_notebooks():
    """Execute the notebooks (they present results; they compute nothing heavy)."""
    for notebook, spec in notebook_tasks.items():
        pyfile_path = Path(spec["path"])
        notebook_path = pyfile_path.with_suffix(".ipynb")
        yield {
            "name": notebook,
            "actions": [
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
            ],
            "file_dep": [pyfile_path, *RESULTS],
            "targets": [OUTPUT_DIR / f"{notebook_path.stem}.html",
                        OUTPUT_DIR / f"{notebook_path.stem}.ipynb"],
            "clean": True,
        }


def task_run_pytest():
    """Run pytest (doctests and tests in src/)."""
    test_output = OUTPUT_DIR / "pytest_results.xml"

    def run_pytest():
        import subprocess

        result = subprocess.run(["pytest", f"--junitxml={test_output}"])
        if result.returncode != 0:
            Path(test_output).unlink(missing_ok=True)
            raise RuntimeError(f"pytest failed with exit code {result.returncode}")

    return {
        "actions": [run_pytest],
        "targets": [test_output],
        "file_dep": list(Path("./src").glob("*.py")),
        "clean": True,
        "verbosity": 2,
    }
