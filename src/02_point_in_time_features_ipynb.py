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
# # 02. Point-in-Time Features and a Walk-Forward Backtest
#
# ```{admonition} In this guide
# :class: tip
# **A feature is only as good as the day it would have been available.**
# Each feature is built from the cutoff, minus the publication lag of the
# source it will be served from, with an as-of join.
#
# **The backtest repeats what the live competition will do.** Train on the
# past, predict the next quarter, score it the organizers' way, step
# forward. Forty-three quarters, 2016 to 2026.
#
# **Train on what you are scored on.** The score rewards the part of the
# reaction the surprise does not explain. A model trained on that residual
# beats the same model trained on the raw reaction.
# ```
#
# Guide 01 built the events. This guide builds the inputs, seven numbers per
# event from CRSP and I/B/E/S, and tests a sequence of models on them.
# Nothing here reads the earnings call: every input was public days or
# months before the announcement. That is a weakness (the call is where the
# news is) and a strength (the features can be computed the night before,
# with no model to call and no time limit).
#
# **Sections**
#
# - The features, and the lag each one carries.
# - The walk-forward backtest.
# - Which models win, and by how much.
# - What fresher prices would be worth.

# %%
import json

import pandas as pd
from IPython.display import display

import backtest
import features
import figures

pd.set_option("display.width", 140)
summary = pd.read_csv(backtest.BACKTEST_DIR / "summary.csv", index_col="arm")
quarterly = pd.read_parquet(backtest.BACKTEST_DIR / "quarterly.parquet")
feats = features.load_features()

# %% [markdown]
# ## The features
#
# Each feature is computed in `src/features.py`, in three steps: start from
# the event's knowledge cutoff; step back by the publication lag of the
# source the feature will be served from; take the latest value at or
# before that date (an **as-of join**, `pd.merge_asof`).
#
# | Feature | What it is | Source when served | Lag assumed |
# |---|---|---|---|
# | `xret_252` | 12-month return minus VTI's | Compustat daily prices | 5 trading days |
# | `xret_21` | 1-month return minus VTI's | Compustat daily prices | 5 trading days |
# | `log_cap` | log market capitalization | Compustat daily prices | 5 trading days |
# | `vol_63` | volatility of daily returns, 3 months | Compustat daily prices | 5 trading days |
# | `prior_car1` | the stock's reaction to its previous announcement | prices | 5 trading days |
# | `mean_car1_4` | its mean reaction over the previous four | prices | 5 trading days |
# | `prior_surprise` | the previous announcement's surprise | I/B/E/S | 60 calendar days |
#
# Three things are left out on purpose:
#
# - **This quarter's numbers.** They are the announcement itself.
# - **Compustat fundamentals** (the quarterly financial statements). They are
#   filed weeks after the announcement, and WRDS's copy is restated
#   afterwards: a backtest would use numbers nobody had at the time.
# - **Anything from the earnings call.** The competition hands each event's
#   materials to your server; reading them is a model's job, not a
#   pipeline's.
#
# Coverage is high: a missing feature enters the model as the median.

# %%
display(feats[features.ALL_FEATURES].notna().mean().rename("share of events with a value")
        .to_frame().style.format("{:.1%}"))

# %% [markdown]
# ## The walk-forward backtest
#
# `src/backtest.py` runs every model in `ARMS` the same way. For each
# quarter from 2016Q1:
#
# 1. **Train** on every earlier event whose outcome CRSP would already have
#    shown when the quarter began: at least 60 days old.
# 2. **Predict** the quarter's events. Features enter as their percentile in
#    the *training* sample. Not the test quarter's: a live event cannot see
#    the rest of its quarter, so a transform that needs it could not be
#    served.
# 3. **Score** the quarter with the organizers' formula.
#
# One model, quarter by quarter. Every quarter is above zero, but recall
# guide 01: so is a random number, at about 0.0003. The bars are well
# above that.

# %%
figures.quarterly_scores(quarterly, backtest.PRODUCTION_ARM);

# %% [markdown]
# ## Which models win
#
# Each bar is a model's mean score over the 43 quarters, with two standard
# errors.

# %%
arms = ["random", "ridge_prices", "ridge_all", "ridge_all_residual", "hgb_all", "hgb_all_residual"]
labels = {
    "random": "random number (the floor)",
    "ridge_prices": "ridge, price features",
    "ridge_all": "ridge, + the firm's history",
    "ridge_all_residual": "ridge, trained on the residual",
    "hgb_all": "gradient boosting",
    "hgb_all_residual": "gradient boosting, on the residual",
}
figures.arm_bars(summary, arms, labels, highlight=backtest.PRODUCTION_ARM);

# %%
display(summary.loc[arms, ["mean_delta_r2", "se", "t_stat"]].rename(index=labels)
        .style.format({"mean_delta_r2": "{:.4f}", "se": "{:.4f}", "t_stat": "{:.1f}"}))

# %% [markdown]
# Three lessons, in the order the bars teach them:
#
# - **Prices alone carry a signal**, and the firm's own earnings history adds
#   to it.
# - **Training on the residual is worth as much as a new feature.** The raw
#   reaction is partly the surprise, which the score already controls for;
#   a model fit to the raw reaction spends effort predicting the surprise.
#   Fit to the residual (the reaction's rank minus what the surprise
#   explains, quarter by quarter), the same ridge does better.
# - **A nonlinear model helps** (gradient boosting, `sklearn`'s
#   `HistGradientBoostingRegressor`). It is not the served model here because
#   the ridge ships as 86 KB of plain JSON that any server can read, while
#   the boosted trees would ship as a pickle tied to one library version.
#   That trade is a deployment decision, not a statistical one.
#
# For scale: an LLM reading the earnings call does far better than any of
# these. A pipeline of public numbers is a complement to reading the news,
# not a substitute for it.
#
# ## What the served model learned
#
# The production model is `ridge_all_residual`, refit on every event
# (`src/train_production.py`). Its coefficients are in units of "change in
# predicted rank from the bottom to the top of the feature".

# %%
model = json.loads((backtest.OUTPUT_DIR / "model" / "model.json").read_text())
figures.coefficients(model);

# %% [markdown]
# The largest coefficient is negative: a firm that beat estimates last
# quarter tends to react worse this quarter, *given* this quarter's surprise.
# Surprises persist, so part of last quarter's beat is already in this
# quarter's surprise; the rest is a high bar. Small and volatile stocks
# react worse; large ones react better.
#
# ## What fresher prices would be worth
#
# The lag is a parameter, so the backtest can price it. Same model, with the
# prices as of the cutoff itself (lag 0), a week before (the served lag), a
# month, and two months (CRSP's own lag).

# %%
lag_arms = ["ridge_all_lag0", "ridge_all", "ridge_all_lag21", "ridge_all_lag42"]
figures.lag_sweep(summary, lag_arms);

# %% [markdown]
# Fresher prices are worth something, but not much: this model's features
# move slowly. The lesson is the method, not the number. When a source's
# lag is a parameter of the pipeline, the cost of a slower source, or the
# value of a faster one, is one backtest away. And the backtest must use
# the lag the server will face: a backtest at lag 0 for a server that only
# has last week's prices would promise a score the server cannot deliver.
