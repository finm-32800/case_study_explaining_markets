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
# # 01. Explaining Markets: The Event, the Cutoff, and the Score
#
# ```{admonition} In this guide
# :class: tip
# **The competition asks for a rank, not a return.** For each earnings
# announcement, you submit a number from 0 to 1: where you think the stock's
# next-day reaction will rank among all the quarter's announcements.
#
# **Every event has a knowledge cutoff.** The last close before the
# announcement. Nothing dated after it may be used, anywhere in the pipeline.
#
# **The score is what you add beyond the surprise.** The organizers regress
# the reaction's rank on your prediction and the earnings surprise, and keep
# the gain in R² over the surprise alone. A random number scores about
# 1/N, not zero.
# ```
#
# The [Explaining Markets](https://explainingmarkets.ai) competition
# (Koijen and Levy, Chicago Booth, with Optiver) sends each live earnings
# announcement to a server you run, and scores the number you send back.
# This guide builds the competition's event table for every quarter since
# 2014 from two sources you already know, CRSP and I/B/E/S on WRDS, so that a
# model can be tested on twelve years of announcements before it meets a live
# one.
#
# **Sections**
#
# - The event table: one row per announcement.
# - The two clocks of an event: the knowledge cutoff and the effective day.
# - The score, and the two numbers to beat.

# %%
import pandas as pd
from IPython.display import display

import build_events
import figures
from scoring import fast_delta_r2, pct_rank

pd.set_option("display.width", 140)
events = build_events.load_events()
print(f"{len(events):,} announcements from {events['effective_date'].min():%B %Y} "
      f"to {events['effective_date'].max():%B %Y}, "
      f"{events.groupby('quarter').size().median():,.0f} in a typical quarter")

# %% [markdown]
# ## The event table
#
# `src/build_events.py` turns two WRDS tables into the competition's format.
# I/B/E/S's actuals file (`ibes.actu_epsus`) gives the calendar: every
# quarterly earnings announcement, with its date and time. CRSP's daily file
# (`crsp_m_stock.dsf_v2`, the CIZ format from HW 1) gives the outcome. The
# common-stock filter is HW 1's: ordinary shares of operating companies on
# NYSE, NYSE American, or Nasdaq.
#
# The organizers' own archive starts in late 2025, about a year: too short to
# test anything on. Rebuilding it from WRDS gives twelve years. Our version is
# simpler than theirs in three ways (the docstring of `build_events.py`
# lists them). The biggest is the universe: the organizers also require an
# earnings call transcript, which roughly halves the count below.

# %%
figures.events_per_quarter(events);

# %% [markdown]
# The last quarter is short, and not because firms stopped reporting.
# I/B/E/S on WRDS currently ends in late August 2026. Every source has a
# **publication lag**, the time between something happening and the
# database you can query showing it. CRSP's is about two months; I/B/E/S's
# was three months on the day this was built. Keep that in mind: it decides
# which features can be served live.

# %% [markdown]
# ## The two clocks of an event
#
# Every event carries two dates that matter (the paper's equation 5,
# ported from the instructor's full rebuild):
#
# - **The knowledge cutoff** (`cutoff_date`): 16:00 New York time on the last
#   trading day whose close is strictly before the announcement. Your
#   prediction may use only what was public by then.
# - **The effective day** (`effective_date`): the day whose return is scored.
#   It is the announcement's own day if the announcement came before the
#   16:00 close, else the next trading day.
#
# Apple reports after the close, so its cutoff is the close that same day and
# its reaction is scored the next day:

# %%
cols = ["event_id", "crsp_ticker", "event_dt", "cutoff_date", "effective_date"]
display(events.loc[events["crsp_ticker"] == "AAPL", cols].tail(3))

# %% [markdown]
# A firm that reports at 8:00 am has the previous evening's close as its
# cutoff and is scored on the same day. The rule is simple, and it is the
# whole game: anything your pipeline joins to an event must be dated before
# the cutoff, or the backtest will look better than the live competition
# ever will.
#
# ## What is being ranked
#
# The outcome is `car1`: the stock's price return on the effective day,
# minus the return of a broad market ETF (VTI) that day. Most reactions are
# a few percent; a few are enormous.

# %%
figures.reaction_spread(events);

# %% [markdown]
# ## The score
#
# Within each quarter, the organizers turn the reactions and the surprises
# into percentile ranks, from 0 to 1. Your prediction enters as you sent it.
# The score is
#
# $$
# \Delta R^2 = R^2\big(\text{rank}(car1) \sim \text{prediction} + \text{rank}(surprise)\big)
#            - R^2\big(\text{rank}(car1) \sim \text{rank}(surprise)\big).
# $$
#
# Three consequences follow:
#
# - **Only the ordering and the shape matter.** Shifting or rescaling your
#   numbers changes nothing; replacing them with their ranks can.
# - **Predicting the surprise earns nothing.** It is already in the
#   regression. The prize is the part of the reaction the surprise does not
#   explain.
# - **A random number scores above zero.** Adding a regressor never lowers an
#   in-sample R², so pure noise earns about 1/N. With 3,000 events, that is
#   0.0003. That, not zero, is the floor. A constant scores exactly zero,
#   which is why a server that crashes and submits 0.5 is no worse than one
#   that submits noise.
#
# Here is the surprise alone, and the two floors, quarter by quarter. The
# scoring code is a port of the organizers' (`src/scoring.py`).

# %%
ev = events.copy()
ev["y"] = ev.groupby("quarter")["car1"].transform(pct_rank)
ev["s"] = ev.groupby("quarter")["surprise"].transform(pct_rank)
rows = []
for q, g in ev.groupby("quarter"):
    r2_s = g["y"].corr(g["s"]) ** 2
    noise = pd.Series(range(len(g))).sample(frac=1, random_state=0).to_numpy()
    rows.append({"quarter": q, "events": len(g), "R² of the surprise alone": r2_s,
                 "ΔR² of a random number": fast_delta_r2(noise, g["s"].to_numpy(), g["y"].to_numpy())})
floor = pd.DataFrame(rows).set_index("quarter")
display(floor.tail(8).style.format({"R² of the surprise alone": "{:.3f}",
                                    "ΔR² of a random number": "{:.4f}", "events": "{:,}"}))
print(f"Average over {len(floor)} quarters: surprise alone R² = {floor.iloc[:, 1].mean():.3f}, "
      f"random ΔR² = {floor.iloc[:, 2].mean():.4f}")

# %% [markdown]
# The surprise alone explains about 8 percent of the variation in the
# reaction's rank. Everything a contestant does is measured against the other
# 92 percent. The next guide builds features that reach into it, using
# nothing dated after the cutoff.
