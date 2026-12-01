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
# # 03. Recording Experiments and Updating a Live Model
#
# Guide 02 compared a dozen models. Once one of them is live, three questions
# follow: which model is the server running, and where did it come from? When
# a new model looks better, is it really better? How often should the live
# model be refit? This guide answers each from the record the pipeline keeps.
#
# ```{admonition} Objective
# :class: tip
# Use the record the pipeline keeps to answer three questions about a live
# model: where did it come from, is a new one really better, and how often
# should it be refit.
#
# What you will see:
#
# - **Every model the pipeline fits is recorded:** its settings, its data, its
#   code, and its score each quarter, by the pipeline itself.
# - **One quarter of the leaderboard cannot tell two good models apart.** The
#   noise in a quarter's score is a large share of the whole model's value.
# - **Refit every quarter; change the recipe rarely.** Refitting helps a
#   little; how much history you refit on does not matter.
# ```
#

# %%
import json

import pandas as pd
from IPython.display import display

import backtest
import figures

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 60)
summary = pd.read_csv(backtest.BACKTEST_DIR / "summary.csv", index_col="arm")

# %% [markdown]
# ## The record of every model
#
# A results table in a notebook loses information. Change a filter, run
# again, and the old numbers are gone, or are still there with nothing saying
# they came from different data. So the backtest writes its record to files,
# every time it runs:
#
# - **the settings** of each model are its entry in `ARMS` in
#   `src/backtest.py` (the model, the inputs, the target, the price delay, the
#   refitting schedule), so they are in git;
# - **the scores** are in `_output/backtest/summary.csv` (the average and its
#   standard error) and `quarterly.parquet` (every quarter);
# - **the data and the code** are in `run_info.json`: a fingerprint of the
#   input data (a hash of the event and input files) and the git commit.
#   Two results can be compared only when they saw the same data.
#
# The table joins the settings to the scores, best first.

# %%
run_info = json.loads((backtest.BACKTEST_DIR / "run_info.json").read_text())
settings = pd.DataFrame([{
    "model": a.name, "kind": a.model, "target": a.target,
    "price delay": a.price_lag, "refit on": a.window,
} for a in backtest.ARMS]).set_index("model")
table = settings.join(summary[["mean_delta_r2", "se"]]).rename(
    columns={"mean_delta_r2": "mean ΔR²", "se": "s.e."})
table = table.sort_values("mean ΔR²", ascending=False)
display(table.style.format({"mean ΔR²": "{:.4f}", "s.e.": "{:.4f}"}, na_rep=""))
print(f"data fingerprint {run_info['data_fingerprint']}, git commit {run_info['git_commit']}")

# %% [markdown]
# **Takeaway.** Read across a row for everything that produced a score. All
# the models were run on the same data, from the same commit, so their scores
# are a fair comparison. If the event table changed (a later `END_DATE`, a
# fixed join), the fingerprint would change, and results before and after
# could no longer be compared.

# %% [markdown]
# ## The served model and its manifest
#
# `src/train_production.py` fits the chosen recipe once more, on every
# announcement, and writes two files: `model.json`, which the server loads,
# and `manifest.json`, which says where it came from. The competition
# requires a *model card*, a public description of how each entry works,
# kept accurate when the method changes. The manifest is what you write it
# from.

# %%
manifest = json.loads((backtest.OUTPUT_DIR / "model" / "manifest.json").read_text())
display(pd.Series({
    "recipe": manifest["recipe"],
    "data window ends (END_DATE)": manifest["trained_through"],
    "first announcement": manifest["first_event"],
    "last scored day": manifest["last_event"],
    "announcements": f"{manifest['n_events']:,}",
    "data fingerprint": manifest["data_fingerprint"],
    "git commit": manifest["git_commit"],
    "backtest mean ΔR²": f"{manifest['backtest_mean_delta_r2']:.4f}",
}, name="").to_frame())

# %% [markdown]
# **Takeaway.** The model was fit on 178,110 announcements. The data window
# ends September 30, 2026, but WRDS's copy of I/B/E/S ended with an
# announcement on August 20, after the close, so the last scored day is
# August 21 (guide 01). The fingerprint and the commit tie
# the served model to the backtest that chose it.
#
# *Promotion* is the deliberate step that makes a model the one the server
# runs: copy these two files into the server's folder, redeploy, and update
# the model card. `doit` never does this by itself.

# %% [markdown]
# ## How noisy is the leaderboard?
#
# The live leaderboard scores each entry on the quarter's announcements so
# far: a few hundred in the first weeks, about 2,500 by the end. To see how
# much luck moves a score of that size, take one quarter of the backtest,
# draw that many of its announcements at random (with replacement), score the
# served model's predictions on them, and repeat 200 times. The spread of
# those 200 scores is the noise. The chart averages it over the 43 quarters.

# %%
noise = pd.read_csv(backtest.BACKTEST_DIR / "noise.csv")
figures.noise_by_sample_size(noise["n_events"], noise["sd_delta_r2"]);

# %%
edge = manifest["backtest_mean_delta_r2"]
display(noise.assign(**{"share of the model's value": noise["sd_delta_r2"] / edge})
        .rename(columns={"n_events": "announcements scored", "sd_delta_r2": "s.d. of the score"})
        [["announcements scored", "s.d. of the score", "share of the model's value"]]
        .style.format({"s.d. of the score": "{:.4f}", "share of the model's value": "{:.0%}"})
        .hide(axis="index"))

# %% [markdown]
# **Takeaway.** With 500 announcements, luck moves the score by about as much
# as the model is worth (0.0084). Even with a full quarter of 2,500, it moves
# by about 40% of it. A new model that pulls ahead on the leaderboard for a
# few weeks has not shown it is better. Compare models on the backtest,
# quarter by quarter over many quarters, and write the rule for switching
# before looking at the result, for example: switch only if the new model is
# ahead by two standard errors of the difference across quarters.

# %% [markdown]
# ## How often to refit
#
# Three schedules for the served recipe: refit every quarter on all earlier
# announcements (the served schedule), refit every quarter on the last three
# years only, and fit once on 2014 to 2018 and never again.

# %%
cadence = [backtest.PRODUCTION_ARM, "rolling_3y", "fit_once_2018"]
figures.arm_bars(summary, cadence, {
    backtest.PRODUCTION_ARM: "refit every quarter, all history (served)",
    "rolling_3y": "refit every quarter, last 3 years",
    "fit_once_2018": "fit once, through 2018",
}, title="Does refitting help?", highlight=backtest.PRODUCTION_ARM);

# %% [markdown]
# **Takeaway.** Refitting helps, modestly: the model fit once and frozen
# scores 0.0074 against 0.0084, and does worse in most quarters. How much
# history it is refit on hardly matters (0.0086 on three years). The
# relationships drift slowly, so a refit each quarter, when CRSP adds the
# quarter's reactions, is enough.

# %% [markdown]
# ## The routine of a live entry
#
# | What | How often | How |
# |---|---|---|
# | Rebuild the inputs from the latest prices | every night | `doit live_features`, from `cron` |
# | Refit the same recipe on newer announcements | each quarter | `doit`, after moving `END_DATE` |
# | Change the recipe | rarely, by a rule written in advance | the backtest |
# | Promote and deploy | only after a refit or a change | by hand |
#
# The server itself (`serving/predict.py` in the case study, dropped into
# the organizers' starter on Modal) only looks up last night's inputs and
# applies `model.json`. The nightly inputs come from Compustat's daily prices
# and the backtest's from CRSP, so the same input has two sources. An input
# computed one way in the backtest and another way live is *train-serve
# skew*. The nightly job (`src/build_live_features.py`) measures it each
# time it runs. On November 30, 2026, over the 799,060 stock-days both sources
# covered, their daily returns correlated at 0.965, not 1.
#
# ```{admonition} Stop and discuss
# :class: note
# The two sources' returns correlate at 0.97. How would you find out which
# stocks and days account for the gap, and what would you do about it?
# ```
#
# **Bottom line.** Keep a record of every model; judge models on the
# backtest, not the leaderboard; refit each quarter; and promote by hand, with
# the manifest and the model card updated together.
