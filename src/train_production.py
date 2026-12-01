"""Fit the production model on every event, and write the artifact the server loads.

The backtest says which recipe to serve (``backtest.PRODUCTION_ARM``). This
script fits that recipe once more on all the events up to ``END_DATE`` and
writes two files to ``_output/model/``:

- ``model.json``: everything ``predict()`` needs and nothing else: the
  feature names, each feature's training quantiles, the ridge coefficients.
  Plain JSON, so the server needs numpy only, and no library version can
  break it (a pickle can).
- ``manifest.json``: where the model came from: the recipe, the data
  fingerprint, the git commit, the training window, how many events, and the
  backtest score of the same recipe. This is the model card's raw material.

It is logged to MLflow as a run of its own, tagged ``stage=production``.

Promotion is a separate, deliberate step: copy ``_output/model/`` into
``serving/model/``, commit, deploy (``serving/README.md``). ``doit`` never
deploys.

    python ./src/train_production.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import backtest
from settings import END_DATE, config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
MODEL_DIR = OUTPUT_DIR / "model"


def fit(arm, panel):
    cols = list(arm.feature_set)
    ref = backtest.fit_reference(panel, cols)
    X = backtest.apply_reference(panel, ref)
    y = panel["y_resid"] if arm.target == "residual" else panel["y"]
    model = Ridge(alpha=arm.alpha).fit(X, y)
    # A residual model predicts around 0; the score ignores a shift, and the
    # portal wants a number in [0, 1], so center the prediction at 0.5.
    offset = 0.5 if arm.target == "residual" else 0.0
    return {
        "recipe": arm.name,
        "features": cols,
        "reference": {c: ref[c].round(8).tolist() for c in cols},
        "intercept": float(model.intercept_) + offset,
        "coef": dict(zip(cols, model.coef_.round(8).tolist())),
    }


def main():
    arm = next(a for a in backtest.ARMS if a.name == backtest.PRODUCTION_ARM)
    panel = backtest.load_panel(arm.price_lag)
    model = fit(arm, panel)
    summary = pd.read_csv(backtest.BACKTEST_DIR / "summary.csv", index_col="arm")
    run_info = json.loads((backtest.BACKTEST_DIR / "run_info.json").read_text())
    manifest = {
        "recipe": arm.name,
        "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(arm).items()},
        "trained_through": END_DATE,
        "first_event": str(panel["effective_date"].min().date()),
        "last_event": str(panel["effective_date"].max().date()),
        "n_events": int(len(panel)),
        "data_fingerprint": run_info["data_fingerprint"],
        "git_commit": run_info["git_commit"],
        "backtest_mean_delta_r2": float(summary.loc[arm.name, "mean_delta_r2"]),
        "backtest_se": float(summary.loc[arm.name, "se"]),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "model.json").write_text(json.dumps(model))
    (MODEL_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    mlflow = backtest.mlflow_setup()
    with mlflow.start_run(run_name=f"production_{arm.name}"):
        mlflow.log_params({"recipe": arm.name, "trained_through": END_DATE,
                           "n_events": manifest["n_events"]})
        mlflow.set_tags({"stage": "production", "data_fingerprint": manifest["data_fingerprint"],
                         "git_commit": manifest["git_commit"]})
        mlflow.log_metric("backtest_mean_delta_r2", manifest["backtest_mean_delta_r2"])
        mlflow.log_artifacts(str(MODEL_DIR), artifact_path="model")
    coefs = ", ".join(f"{k} {v:+.3f}" for k, v in model["coef"].items())
    print(f"{arm.name}: {manifest['n_events']:,} events through {END_DATE}; {coefs}")


def predict_one(model, feature_values):
    """The served prediction for one event: the same transform and the same
    coefficients as the backtest. ``serving/predict.py`` carries a copy.

    >>> m = {"features": ["x"], "reference": {"x": [0.0, 1.0, 2.0]}, "intercept": 0.5,
    ...      "coef": {"x": 0.2}}
    >>> round(predict_one(m, {"x": 2.0}), 3), predict_one(m, {})
    (0.6, 0.5)
    """
    z = model["intercept"]
    for c in model["features"]:
        x = feature_values.get(c)
        ref = np.asarray(model["reference"][c])
        if x is None or not np.isfinite(x) or len(ref) == 0:
            continue
        q = np.searchsorted(ref, x, side="right") / len(ref) - 0.5
        z += model["coef"][c] * q
    return float(z)


if __name__ == "__main__":
    main()
