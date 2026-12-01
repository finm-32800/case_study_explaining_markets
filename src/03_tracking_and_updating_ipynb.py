# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 03. Tracking Experiments and Updating a Live Model
#
# ```{admonition} In this guide
# :class: tip
# **Every experiment is a run.** Its parameters, its data, its code, its
# score, and its outputs are recorded together, by the pipeline, in MLflow.
#
# **A leaderboard of a few hundred events is mostly noise.** The model's
# whole edge is smaller than the noise in one quarter of 500 events. Decide
# with a backtest, not the leaderboard.
#
# **Refresh the data often; change the recipe rarely.** Refitting more
# often barely moves the score; a deliberate, recorded promotion is the only
# way a new recipe reaches the server.
# ```
#
# Guide 02 compared a dozen models. Every one of them was run by
# `uv run doit`, and every run was logged. This guide reads that log, and
# asks the questions a contestant faces once the server is live: which run
# is the one serving? Should it be refit every week? When is a new recipe
# good enough to replace it?
#
# **Sections**
#
# - The run log: MLflow.
# - From a run to the served model: the manifest.
# - How noisy is a leaderboard?
# - How often to refit.
# - What reaches the server, and when.

# %%
import json

import pandas as pd
from IPython.display import display

import backtest
import figures

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 60)

# %% [markdown]
# ## The run log
#
# `src/backtest.py` wraps each model in `mlflow.start_run()` and logs four
# kinds of thing:
#
# - **Parameters**: every field of the `Arm` (model, features, target, lag,
#   training window) and the pipeline's constants.
# - **Metrics**: the mean score, its standard error, and the score of every
#   quarter as a step.
# - **Tags**: the git commit and a fingerprint of the input data, so that
#   two runs can be compared only when they saw the same data.
# - **Artifacts**: the per-quarter table.
#
# The log is a SQLite file, `_output/mlflow.db`. Reading it back is one call;
# `uv run mlflow ui --backend-store-uri sqlite:///_output/mlflow.db` opens
# the same thing in a browser.

# %%
mlflow = backtest.mlflow_setup()
runs = mlflow.search_runs(experiment_names=[backtest.EXPERIMENT], order_by=["start_time DESC"])
runs = runs.drop_duplicates("tags.mlflow.runName")  # the latest run of each name
cols = {
    "tags.mlflow.runName": "run",
    "params.model": "model",
    "params.target": "target",
    "params.price_lag": "lag",
    "params.window": "window",
    "metrics.mean_delta_r2": "mean ΔR²",
    "metrics.se": "s.e.",
    "tags.data_fingerprint": "data",
    "tags.git_commit": "commit",
}
table = runs[list(cols)].rename(columns=cols)
table = table[~table["run"].str.startswith("production")].sort_values("mean ΔR²", ascending=False)
display(table.style.format({"mean ΔR²": "{:.4f}", "s.e.": "{:.4f}"}, na_rep="").hide(axis="index"))

# %% [markdown]
# Every run in this table has the same `data` fingerprint, which is what
# makes the column of scores comparable. Change the event table (move
# `END_DATE`, fix a bug in a join) and the fingerprint changes: runs before
# and after are no longer a comparison of models.
#
# ## From a run to the served model
#
# `src/train_production.py` refits the chosen recipe on every event and
# writes two files. `model.json` is what the server loads. `manifest.json`
# is how anyone, including the competition's auditors, can tell where it
# came from. The rules require a model card that stays accurate while the
# model changes; the manifest is its raw material.

# %%
manifest = json.loads((backtest.OUTPUT_DIR / "model" / "manifest.json").read_text())
print(json.dumps({k: v for k, v in manifest.items() if k != "params"}, indent=2))

# %% [markdown]
# ## How noisy is a leaderboard?
#
# The live leaderboard scores a few hundred events a quarter. Take the
# production model's predictions, draw a random subset of a quarter's events,
# score it, repeat: the spread across draws is how much the score moves for
# reasons that have nothing to do with the model.

# %%
noise = pd.read_csv(backtest.BACKTEST_DIR / "noise.csv")
figures.noise_by_sample_size(noise["n_events"], noise["sd_delta_r2"]);

# %%
edge = manifest["backtest_mean_delta_r2"]
for _, r in noise.iterrows():
    print(f"{int(r.n_events):>5,} events: s.d. of the score {r.sd_delta_r2:.4f} "
          f"({r.sd_delta_r2 / edge:.1f} times the model's whole edge of {edge:.4f})")

# %% [markdown]
# With 500 events, one quarter's score moves by about as much as the model
# is worth. A change to the recipe that looks like a win on the leaderboard
# after a few weeks is, more often than not, luck. Two habits follow:
#
# - **Decide with the backtest**, over many quarters, and compare runs on the
#   same data fingerprint.
# - **Write the rule before you look.** "Promote if the new recipe beats the
#   old one by two standard errors, paired by quarter, over the backtest" is
#   a rule; "it looks better" is not.
#
# ## How often to refit
#
# Three schedules for the same recipe: refit every quarter on all past
# events (expanding), refit every quarter on the last three years only
# (rolling), and fit once on 2014 to 2018 and never again (frozen).

# %%
summary = pd.read_csv(backtest.BACKTEST_DIR / "summary.csv", index_col="arm")
cadence = ["ridge_all", "ridge_all_rolling12q", "ridge_all_frozen2018"]
figures.arm_bars(summary, cadence, {
    "ridge_all": "refit every quarter, all history",
    "ridge_all_rolling12q": "refit every quarter, last 3 years",
    "ridge_all_frozen2018": "fit once, through 2018",
}, title="Does refitting help?");

# %% [markdown]
# It hardly matters. The relationships this model uses (momentum, size,
# volatility, the firm's own history) are stable, so seven more years of data
# do not move the coefficients enough to change the ranking of stocks. What
# does change every day is the **data**: the features of tomorrow's
# announcers. So the routine of a live entry is:
#
# | What | How often | Who runs it |
# |---|---|---|
# | Rebuild the feature table from the latest prices | every night | a scheduler (`doit live_features`, from cron) |
# | Refit the same recipe on newer events | each quarter, when CRSP adds one | `doit`, after moving `END_DATE` |
# | Change the recipe | rarely, by a written rule | you, with the backtest and MLflow |
# | Deploy | only after a promotion | you, by hand |
#
# That table is most of what people mean by **MLOps**: the model is the
# smallest part. The rest is knowing what is serving, where it came from,
# what it was tested on, and what would have to be true to replace it.
#
# ## What reaches the server
#
# The server (`serving/predict.py`, dropped into the organizers' Modal
# starter) does almost nothing when an event arrives: it looks the ticker up
# in last night's feature table and applies `model.json`. Everything slow
# (pulling, joining, fitting) happened earlier, on a schedule. That split,
# a batch pipeline that prepares and a thin server that answers, is the
# usual shape of a deployed model, and the reason the 5-minute deadline is
# never a worry here.
#
# The nightly table comes from a different source than the backtest
# (Compustat's daily prices rather than CRSP's, because CRSP runs two months
# behind), and two sources for one feature is a risk of **train-serve
# skew**. The nightly job measures it each run: on the days both cover, the
# two sources' daily returns correlate at about 0.97, not 1. A gap like that
# is worth knowing about before it costs a quarter.
