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
# Guide 01 built the table of announcements and the scoring rule. This guide
# builds the inputs a model sees for each announcement, then asks how well a
# dozen models would have done if they had entered the competition every
# quarter since 2016.
#
# ```{admonition} Objective
# :class: tip
# Build seven inputs exactly as the live server will see them, and estimate
# how a dozen models would have scored had they entered every quarter since
# 2016.
#
# What you will see:
#
# - **Each input is built the way the live server will build it.** We start
#   from the knowledge cutoff and step back by the delay of the source the
#   server will read.
# - **The backtest replays the competition.** Fit on the past, predict the next
#   quarter, score it with the organizers' rule, step forward: 43 quarters.
# - **Fit the model to what is scored.** The score ignores the part of a
#   reaction the surprise explains; a model fit to the rest does better.
# ```
#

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
# ## The seven inputs, and the delay each one carries
#
# A backtest can read CRSP for any past date. The live server cannot: CRSP's
# daily file is updated monthly and runs about two months behind. For recent
# prices, the server reads Compustat's daily prices on WRDS, which run a few
# days behind. So the backtest takes every price input as of five trading
# days before the cutoff, the delay we allow the server's source.
#
# The same goes for I/B/E/S. WRDS updates it monthly, so an announcement
# usually appears within one or two months. The previous quarter's surprise is
# used only if it is at least 60 days old; since the previous announcement is
# usually about 90 days back, it is usually in. That is an assumption, and on
# the day this was built WRDS's copy was three months behind. When the live
# server lacks a surprise the backtest had, that is train-serve skew (guide
# 03), and the cost is small: the model treats the input as average.
#
# | Input | What it is | Delay assumed |
# |---|---|---|
# | `xret_252` | the stock's return over the past year, minus VTI's | 5 trading days |
# | `xret_21` | the same over the past month | 5 trading days |
# | `log_cap` | log market value | 5 trading days |
# | `vol_63` | volatility of daily returns over three months | 5 trading days |
# | `prior_car1` | the stock's reaction to its previous announcement | 5 trading days |
# | `mean_car1_4` | its average reaction over the previous four | 5 trading days |
# | `prior_surprise` | the previous announcement's earnings surprise | 60 calendar days |
#
# In code (`src/features.py`), each input is an **as-of join**
# (`pd.merge_asof`): the latest value dated at or before the cutoff minus the
# delay. This quarter's own results are left out, since they are the
# announcement itself, and so is anything from the earnings call. The table
# shows how often each input is available.

# %%
display(feats[features.ALL_FEATURES].notna().mean().rename("share of announcements with a value")
        .to_frame().style.format("{:.1%}"))

# %% [markdown]
# **Takeaway.** Every input is there for more than 90% of announcements. When
# one is missing (a recent listing has no year of returns, say), the model
# treats it as average.

# %% [markdown]
# ## The walk-forward backtest
#
# `src/backtest.py` does this for each quarter from 2016 on, the first two
# years of data serving only for training:
#
# 1. **Fit** the model on every earlier announcement whose reaction CRSP would
#    already have shown when the quarter began: at least 60 days old.
# 2. **Predict** each announcement of the quarter from its seven inputs. Each
#    input enters as its percentile among the training announcements. It
#    cannot be a percentile within the quarter being predicted: a live server
#    answers one announcement at a time and never sees the rest of the
#    quarter.
# 3. **Score** the quarter with the organizers' rule from guide 01.
#
# The chart shows the score of the model we serve, a ridge regression
# described below, one bar per quarter; the dashed line is its
# average.

# %%
figures.quarterly_scores(quarterly, backtest.PRODUCTION_ARM);

# %% [markdown]
# **Takeaway.** About 0.008 a quarter on average, but it swings a lot: from
# almost nothing in the worst quarter to 0.022 in the best. Every bar is above
# zero, as a random number's would be (0.0002 in the table below, about what
# guide 01 found); what matters is how far above that floor the average is.
# Part of each swing is luck in which announcements a quarter happens to
# have; guide 03 measures how much.

# %% [markdown]
# ## The models, and which ones win
#
# - **Ridge regression** is a linear regression with a penalty that keeps the
#   coefficients small, so that a few noisy inputs do not dominate.
# - **Gradient boosting** (`sklearn`'s `HistGradientBoostingRegressor`) adds
#   up many small decision trees, which lets it find nonlinear patterns.
# - **The target.** A model can be fit to the rank of the reaction, or to
#   the *residual*: the rank of the reaction minus the part the surprise
#   explains, fit within each quarter. The score measures only the residual
#   part, so a model fit to it spends no effort predicting the surprise.
#
# In the names below, `prices` means the four price inputs, and `all` adds
# the three history inputs. Each bar is a model's average score over the 43
# quarters, with two standard errors.

# %%
models = ["random", "ridge_prices", "ridge_all", "ridge_all_residual", "hgb_all", "hgb_all_residual"]
labels = {
    "random": "a random number",
    "ridge_prices": "ridge, price inputs",
    "ridge_all": "ridge, all seven inputs",
    "ridge_all_residual": "ridge, all seven, fit to the residual (served)",
    "hgb_all": "gradient boosting, all seven",
    "hgb_all_residual": "gradient boosting, fit to the residual",
}
figures.arm_bars(summary, models, labels, highlight=backtest.PRODUCTION_ARM);

# %%
display(summary.loc[models, ["mean_delta_r2", "se"]].rename(index=labels).rename_axis("model")
        .rename(columns={"mean_delta_r2": "mean ΔR² per quarter", "se": "standard error"})
        .style.format("{:.4f}"))

# %% [markdown]
# **Takeaway.** Each step adds a little:
#
# - The four price inputs alone score 0.0050. Adding the stock's own history
#   brings the ridge to 0.0066.
# - Fitting the same ridge to the residual brings it to 0.0084. Changing the
#   target is worth as much as the three history inputs.
# - Gradient boosting fit to the residual scores 0.0126, the best here.
#
# We serve the ridge anyway. Its fitted model is 86 KB of plain numbers,
# which any server can read; the boosted trees would be a Python object saved
# with one version of `sklearn` and loadable only with that version. Serving
# the better model is a reasonable next step, once the server pins that
# version.

# %% [markdown]
# ## What the served model learned
#
# `src/train_production.py` fits the served recipe once more, on every
# announcement. Each input enters as a percentile centered at zero, so a
# coefficient is the change in the predicted rank from a stock at the bottom
# of that input to one at the top.

# %%
model = json.loads((backtest.OUTPUT_DIR / "model" / "model.json").read_text())
figures.coefficients(model);

# %% [markdown]
# **Takeaway.** The largest coefficient is on last quarter's surprise, and it
# is negative. Surprises persist: a company that beat estimates last quarter
# tends to beat them again, and the score already credits this quarter's
# surprise. Given that surprise, a stock that beat last time reacts worse
# than one that did not. Small and volatile stocks react worse; large ones
# react better.

# %% [markdown]
# ## What fresher prices would be worth
#
# The delay is a setting of the pipeline, so the backtest can try others: the
# served model with prices as of the cutoff itself (0 days), a week before
# (5, the served setting), a month (21), and two months (42, CRSP's own lag).

# %%
lag_models = ["lag0", backtest.PRODUCTION_ARM, "lag21", "lag42"]
figures.lag_sweep(summary, lag_models);

# %%
lag_table = summary.loc[lag_models, ["mean_delta_r2"]].rename_axis("price delay").rename(
    index={"lag0": "0 days", backtest.PRODUCTION_ARM: "5 days (served)", "lag21": "21 days", "lag42": "42 days"},
    columns={"mean_delta_r2": "mean ΔR² per quarter"})
display(lag_table.style.format("{:.4f}"))

# %% [markdown]
# **Takeaway.** Same-day prices would score about 0.0093 instead of 0.0084.
# Beyond a week, more delay costs almost nothing, because these inputs change
# slowly. A faster price source is worth about 0.001 a quarter to this model,
# and the backtest must use the delay the server will actually face: scored
# at 0 days, a server with week-old prices would be promised 0.0093 and
# deliver 0.0084.
#
# ```{admonition} Stop and discuss
# :class: note
# Which inputs would you add to this model? For each one, what is its source,
# how far behind does that source run, and could the server reach it the
# night before an announcement?
# ```
#
# **Bottom line.** Seven inputs, each delayed the way the server will see it,
# and a ridge regression fit to the residual: about 0.008 a quarter over 43
# quarters. Guide 03 is about choosing among models like these and keeping a
# live one up to date.
