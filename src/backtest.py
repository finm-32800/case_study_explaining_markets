"""A walk-forward backtest of every model in ``ARMS``, each run logged to MLflow.

For each test quarter, from ``FIRST_TEST_QUARTER`` to the last quarter of
the event table:

1. **Train** on every earlier event whose outcome would already have been in
   CRSP when the quarter began: effective day at least ``TRAIN_EMBARGO_DAYS``
   before the quarter's first day (CRSP runs about two months behind).
2. **Predict** each event of the test quarter from its point-in-time
   features (``features.py``).
3. **Score** the quarter the way the organizers do: the gain in R2 from
   adding the prediction to a regression of the return's rank on the
   surprise's rank (``scoring.py``).

Features enter the models as ranks against the *training* sample, never
against the test quarter: a live event cannot see the rest of its quarter,
so a transform that needs the whole quarter could not be served.

Every arm is one MLflow run with its parameters (model, features, lags,
training window), its metrics (mean score, standard error, the score of
each quarter as a step), the data fingerprint and the git commit as tags,
and the per-quarter table as an artifact. The runs land in
``_output/mlflow.db``; ``uv run mlflow ui --backend-store-uri
sqlite:///_output/mlflow.db`` opens them in a browser.

    python ./src/backtest.py
"""

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import build_events
import features
from scoring import fast_delta_r2, pct_rank
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
BACKTEST_DIR = OUTPUT_DIR / "backtest"
MLFLOW_URI = f"sqlite:///{OUTPUT_DIR / 'mlflow.db'}"
MLFLOW_ARTIFACTS = (OUTPUT_DIR / "mlartifacts").as_uri()
EXPERIMENT = "explaining_markets_backtest"

FIRST_TEST_QUARTER = "2016Q1"
TRAIN_EMBARGO_DAYS = 60


@dataclass(frozen=True)
class Arm:
    """One model to backtest. Everything that changes the result is a field,
    and every field is logged as an MLflow parameter."""

    name: str
    model: str = "ridge"  # "ridge", "hgb", "random", or "constant"
    feature_set: tuple = tuple(features.ALL_FEATURES)
    target: str = "rank"  # "rank" of car1, or its "residual" on the surprise rank
    price_lag: int = features.PRICE_LAG_DAYS
    window: str = "expanding"  # "expanding", "rolling_12q", or "frozen_2018"
    alpha: float = 10.0
    group: str = field(default="model", compare=False)


ARMS = [
    Arm("constant", model="constant", feature_set=(), group="model"),
    Arm("random", model="random", feature_set=(), group="model"),
    Arm("ridge_prices", feature_set=tuple(features.PRICE_FEATURES), group="model"),
    Arm("ridge_all", group="model"),
    Arm("hgb_all", model="hgb", group="model"),
    Arm("ridge_all_residual", target="residual", group="model"),
    Arm("hgb_all_residual", model="hgb", target="residual", group="model"),
    Arm("ridge_all_lag0", price_lag=0, group="lag"),
    Arm("ridge_all_lag21", price_lag=21, group="lag"),
    Arm("ridge_all_lag42", price_lag=42, group="lag"),
    Arm("ridge_all_rolling12q", window="rolling_12q", group="cadence"),
    Arm("ridge_all_frozen2018", window="frozen_2018", group="cadence"),
]
#: The arm that ``train_production.py`` fits and serving loads.
PRODUCTION_ARM = "ridge_all_residual"


# ----------------------------------------------------------------------------
# Feature transform: ranks against the training sample (servable)
# ----------------------------------------------------------------------------


#: Points of the quantile grid a feature is ranked against. Small enough to
#: ship inside the served model as JSON; the backtest uses the same grid, so
#: the backtest and the server compute the same number.
REFERENCE_POINTS = 1001


def fit_reference(train, cols):
    """Each feature's training quantiles: the reference a live value is ranked in."""
    grid = np.linspace(0, 1, REFERENCE_POINTS)
    ref = {}
    for c in cols:
        vals = train[c].dropna().to_numpy()
        ref[c] = np.quantile(vals, grid) if len(vals) else np.array([])
    return ref


def apply_reference(df, reference):
    """Each feature as its percentile in the training sample, centered at 0; missing is 0.

    >>> ref = {"x": np.array([1.0, 2.0, 3.0, 4.0])}
    >>> apply_reference(pd.DataFrame({"x": [0.0, 2.5, np.nan, 9.0]}), ref)["x"].tolist()
    [-0.5, 0.0, 0.0, 0.5]
    """
    out = pd.DataFrame(index=df.index)
    for c, ref in reference.items():
        x = df[c].to_numpy(dtype=float)
        if len(ref) == 0:
            out[c] = 0.0
            continue
        q = np.searchsorted(ref, x, side="right") / len(ref) - 0.5
        out[c] = np.where(np.isnan(x), 0.0, q)
    return out


# ----------------------------------------------------------------------------
# One arm, one quarter at a time
# ----------------------------------------------------------------------------


def _residual(g):
    beta = np.polyfit(g["s"], g["y"], 1)
    return g["y"] - np.polyval(beta, g["s"])


def add_targets(panel):
    """The within-quarter ranks the organizers score on, and the residual target.

    ``y_resid`` is the part of the return's rank the surprise does not
    explain, from a regression within each quarter: the thing the score
    rewards. A quarter's residual uses only that quarter, so training on past
    quarters never borrows from the test quarter.
    """
    panel = panel.copy()
    panel["y"] = panel.groupby("quarter")["car1"].transform(pct_rank)
    panel["s"] = panel.groupby("quarter")["surprise"].transform(pct_rank)
    panel["y_resid"] = panel.groupby("quarter", group_keys=False)[["y", "s"]].apply(_residual)
    return panel


def training_rows(panel, quarter_start, window):
    known = panel["effective_date"] < quarter_start - pd.Timedelta(days=TRAIN_EMBARGO_DAYS)
    if window == "rolling_12q":
        known &= panel["effective_date"] >= quarter_start - pd.DateOffset(months=36)
    elif window == "frozen_2018":
        known &= panel["effective_date"] <= pd.Timestamp("2018-12-31")
    return panel[known]


def fit_predict(arm, train, test):
    if arm.model == "random":
        # The honest null: a number unrelated to anything. It scores about
        # 1/N, not zero, because adding a regressor never lowers R2.
        return np.random.default_rng(int(test["quarter"].iloc[0][:4])).uniform(size=len(test))
    if arm.model == "constant" or not arm.feature_set:
        return np.full(len(test), 0.5)
    cols = list(arm.feature_set)
    ref = fit_reference(train, cols)
    X_train, X_test = apply_reference(train, ref), apply_reference(test, ref)
    y = train["y_resid"] if arm.target == "residual" else train["y"]
    if arm.model == "ridge":
        model = Ridge(alpha=arm.alpha)
    elif arm.model == "hgb":
        model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500,
            l2_regularization=1.0, random_state=0,
        )
    else:
        raise ValueError(arm.model)
    model.fit(X_train, y)
    return model.predict(X_test)


def run_arm(arm, panel):
    """The walk-forward for one arm: a row per test quarter."""
    rows = []
    quarters = sorted(q for q in panel["quarter"].unique() if q >= FIRST_TEST_QUARTER)
    preds = []
    for q in quarters:
        start = pd.Period(q, "Q").start_time
        test = panel[panel["quarter"] == q]
        train = training_rows(panel, start, arm.window)
        p = fit_predict(arm, train, test)
        score = fast_delta_r2(p, test["s"].to_numpy(), test["y"].to_numpy())
        rows.append({"arm": arm.name, "quarter": q, "n_events": len(test),
                     "n_train": len(train), "delta_r2": score})
        preds.append(pd.DataFrame({"event_id": test["event_id"].to_numpy(), "arm": arm.name,
                                   "prediction": p}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


NOISE_SIZES = (250, 500, 1000, 2000)


def noise_table(panel, preds, arm_name, sizes=NOISE_SIZES, draws=200, seed=0):
    """How much one quarter's score moves when the same model meets other events.

    For each test quarter, draw ``n`` of its events at random, score the
    arm's predictions on them, repeat; the standard deviation across draws,
    averaged over quarters, is the noise in a leaderboard of ``n`` events.
    """
    rng = np.random.default_rng(seed)
    d = panel[["event_id", "quarter", "y", "s"]].merge(
        preds[preds["arm"] == arm_name], on="event_id")
    rows = []
    for n in sizes:
        sds = []
        for _, g in d.groupby("quarter"):
            if len(g) < n:
                continue
            p, sv, yv = g["prediction"].to_numpy(), g["s"].to_numpy(), g["y"].to_numpy()
            scores = []
            for _ in range(draws):
                i = rng.choice(len(g), size=n, replace=False)
                scores.append(fast_delta_r2(p[i], sv[i], yv[i]))
            sds.append(np.std(scores))
        rows.append({"n_events": n, "sd_delta_r2": float(np.mean(sds)), "n_quarters": len(sds)})
    return pd.DataFrame(rows)


def summarize(quarterly):
    g = quarterly.groupby("arm")["delta_r2"]
    out = pd.DataFrame({
        "mean_delta_r2": g.mean(),
        "se": g.std() / np.sqrt(g.count()),
        "share_positive": g.apply(lambda s: (s > 0).mean()),
        "n_quarters": g.count(),
    })
    out["t_stat"] = out["mean_delta_r2"] / out["se"]
    return out


# ----------------------------------------------------------------------------
# Tracking
# ----------------------------------------------------------------------------


def data_fingerprint(paths):
    """A short hash of the input files: two runs with the same fingerprint saw the same data."""
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"


def mlflow_setup():
    import os

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=MLFLOW_ARTIFACTS)
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def log_arm(mlflow, arm, quarterly, fingerprint, commit):
    with mlflow.start_run(run_name=arm.name):
        params = asdict(arm)
        params["feature_set"] = ",".join(arm.feature_set) or "(none)"
        params["first_test_quarter"] = FIRST_TEST_QUARTER
        params["train_embargo_days"] = TRAIN_EMBARGO_DAYS
        params["ibes_lag_days"] = features.IBES_LAG_DAYS
        mlflow.log_params(params)
        mlflow.set_tags({"data_fingerprint": fingerprint, "git_commit": commit, "group": arm.group})
        s = quarterly["delta_r2"]
        mlflow.log_metrics({
            "mean_delta_r2": float(s.mean()),
            "se": float(s.std() / np.sqrt(s.count())),
            "share_positive": float((s > 0).mean()),
        })
        for step, value in enumerate(s):
            mlflow.log_metric("delta_r2_quarter", float(value), step=step)
        path = BACKTEST_DIR / f"quarterly_{arm.name}.csv"
        quarterly.to_csv(path, index=False)
        mlflow.log_artifact(str(path))


def load_panel(price_lag):
    events = build_events.load_events()
    feats = features.load_features(price_lag=price_lag)
    return add_targets(events.merge(feats, on="event_id", how="inner"))


def main():
    BACKTEST_DIR.mkdir(parents=True, exist_ok=True)
    mlflow = mlflow_setup()
    fingerprint = data_fingerprint([DATA_DIR / "events.parquet", DATA_DIR / "features.parquet"])
    commit = git_commit()
    panels = {}
    all_q, all_p = [], []
    for arm in ARMS:
        if arm.price_lag not in panels:
            panels[arm.price_lag] = load_panel(arm.price_lag)
        quarterly, preds = run_arm(arm, panels[arm.price_lag])
        log_arm(mlflow, arm, quarterly, fingerprint, commit)
        all_q.append(quarterly.assign(group=arm.group))
        all_p.append(preds)
        m = quarterly["delta_r2"].mean()
        print(f"{arm.name:24s} mean delta R2 {m:+.4f} over {len(quarterly)} quarters")
    quarterly = pd.concat(all_q, ignore_index=True)
    quarterly.to_parquet(BACKTEST_DIR / "quarterly.parquet", index=False)
    pd.concat(all_p, ignore_index=True).to_parquet(BACKTEST_DIR / "predictions.parquet", index=False)
    summary = summarize(quarterly)
    summary.to_csv(BACKTEST_DIR / "summary.csv")
    preds = pd.concat(all_p, ignore_index=True)
    noise = noise_table(panels[features.PRICE_LAG_DAYS], preds, PRODUCTION_ARM)
    noise.to_csv(BACKTEST_DIR / "noise.csv", index=False)
    (BACKTEST_DIR / "run_info.json").write_text(json.dumps(
        {"data_fingerprint": fingerprint, "git_commit": commit, "arms": [a.name for a in ARMS]},
        indent=2))


if __name__ == "__main__":
    main()
