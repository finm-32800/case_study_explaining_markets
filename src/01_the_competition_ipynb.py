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
# In the [Explaining Markets](https://explainingmarkets.ai) competition, each
# time a company announces its quarterly earnings, you predict how its stock
# will react the next day, relative to every other announcement of the
# quarter. To test an entry before it meets a live announcement, we need the
# competition's history: every past announcement, the stock's reaction, and
# the information that was public beforehand. The organizers' own archive
# starts in late 2025, about one year. This guide rebuilds it from WRDS for
# every quarter since 2014.
#
# ```{admonition} Objective
# :class: tip
# Rebuild the competition's history from WRDS: one row for every
# announcement since 2014, with its knowledge cutoff, the day whose return
# is scored, and the score a prediction would earn.
#
# What you will see:
#
# - **Every announcement becomes one row.** I/B/E/S gives the date and time of
#   each announcement and the earnings surprise; CRSP gives the stock's return.
# - **Every row has a knowledge cutoff:** the last market close before the
#   announcement. Our predictions may use nothing dated after it.
# - **The score is what a prediction adds beyond the earnings surprise.** A
#   constant scores zero; a random number scores about 1/N.
# ```
#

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
# Two WRDS databases go into it. **I/B/E/S** (Institutional Brokers'
# Estimate System) records analysts' forecasts of each company's earnings per
# share and the earnings the company then reported, with the date and time of
# the announcement. It is new in this course. **CRSP** gives the daily
# returns, from the same daily file and with the same common-stock filter as
# HW 1. I/B/E/S identifies a company by its own ticker and CRSP by its
# PERMNO, so `src/build_events.py` joins them through a link table WRDS
# maintains, the way HW 1 joined CRSP to Compustat.
#
# The chart counts the announcements in each calendar quarter. Read it for
# the scale, and for the last bar.

# %%
figures.events_per_quarter(events);

# %% [markdown]
# **Takeaway.** About 3,400 announcements a quarter. The organizers score
# fewer, about 2,500, because they also require a transcript of the earnings
# call, which our version does not. The last quarter is short
# because WRDS's copy of I/B/E/S ended on August 20, 2026, when this was
# built. Every source runs some time behind the events it records; that
# delay, the **publication lag**, comes back in guide 02.

# %% [markdown]
# ## The knowledge cutoff and the scored day
#
# Each row carries two dates, set by the competition's rules:
#
# - **The knowledge cutoff** (`cutoff_date`): the market close, at 4:00 pm New
#   York time, on the last trading day that closes before the announcement.
# - **The effective day** (`effective_date`): the day whose return is scored.
#   It is the announcement's own day if the announcement came before that
#   day's close, and otherwise the next trading day.
#
# Apple announces after the close. In the table, `event_dt` is the
# announcement time in New York time, and the cutoff is that same day's
# close:

# %%
cols = ["crsp_ticker", "event_dt", "cutoff_date", "effective_date"]
display(events.loc[events["crsp_ticker"] == "AAPL", cols].tail(3))

# %% [markdown]
# **Takeaway.** Apple's reaction is scored the day after the announcement,
# and everything our model uses must be dated by the close on the day of the
# announcement. A company that announces at 8:00 am is the other case: its
# cutoff is the previous evening's close, and its reaction is scored the same
# day.

# %% [markdown]
# ## What is being ranked
#
# The outcome is the stock's price return on the effective day minus the
# return of a broad market fund, the Vanguard Total Stock Market ETF (VTI),
# that day. The column is `car1`, the paper's name for a one-day abnormal
# return. The histogram clips it at ±20%.

# %%
figures.reaction_spread(events);

# %% [markdown]
# **Takeaway.** Most reactions are a few percent, and a few are enormous.
# Because the competition scores ranks, not returns, one enormous reaction
# counts no more than any other: a prediction only needs to put the
# announcements in the right order.

# %% [markdown]
# ## The score, and the floor to beat
#
# The **earnings surprise** is the reported earnings per share minus the
# analysts' consensus forecast, divided by the stock's price at the cutoff.
# It comes from I/B/E/S. A good surprise tends to bring a good reaction, so
# the organizers measure only what a prediction adds to it. Within each
# quarter, they rank the reactions and the surprises from 0 to 1, then
# compute
#
# $$
# \Delta R^2 = R^2\big(\text{rank}(car1) \sim \text{prediction} + \text{rank}(surprise)\big)
#            - R^2\big(\text{rank}(car1) \sim \text{rank}(surprise)\big).
# $$
#
# Three things follow:
#
# - **Predicting the surprise earns nothing.** It is already in the
#   regression.
# - **A constant earns exactly zero.** So does a server that crashes and
#   answers 0.5 to everything.
# - **A random number earns a little.** Adding any regressor raises an R² a
#   bit by chance, by about 1/N, where N is the number of announcements in
#   the quarter. With 3,400 announcements, about 0.0003. That is the floor a
#   real model has to clear.
#
# The table shows, for the last eight quarters, how much the surprise alone
# explains and what a random number scores. The scoring code is a port of the
# organizers' (`src/scoring.py`).

# %%
ev = events.copy()
ev["y"] = ev.groupby("quarter")["car1"].transform(pct_rank)
ev["s"] = ev.groupby("quarter")["surprise"].transform(pct_rank)
rows = []
for q, g in ev.groupby("quarter"):
    r2_s = g["y"].corr(g["s"]) ** 2
    noise = pd.Series(range(len(g))).sample(frac=1, random_state=0).to_numpy()
    rows.append({"quarter": q, "announcements": len(g), "R² of the surprise alone": r2_s,
                 "ΔR² of a random number": fast_delta_r2(noise, g["s"].to_numpy(), g["y"].to_numpy())})
floor = pd.DataFrame(rows).set_index("quarter")
display(floor.tail(8).style.format({"R² of the surprise alone": "{:.3f}",
                                    "ΔR² of a random number": "{:.4f}", "announcements": "{:,}"}))
print(f"Average over {len(floor)} quarters: R² of the surprise alone {floor.iloc[:, 1].mean():.3f}, "
      f"ΔR² of a random number {floor.iloc[:, 2].mean():.4f}")

# %% [markdown]
# **Takeaway.** The surprise alone explains about 8% of the variation in
# the reactions' ranks. A random number adds 0.0003 on average, a little more
# or less in a given quarter. The leading live entries add about 0.2; the
# model in guide 02 adds about 0.008.
#
# ```{admonition} Stop and discuss
# :class: note
# The score rewards what a prediction adds beyond this quarter's surprise.
# Can a prediction made before the announcement use the surprise at all? What
# about last quarter's surprise?
# ```
#
# **Bottom line.** We have every announcement since 2014, the day whose
# return is scored, the last close we may use, and the scoring rule. Guide 02
# builds the inputs.
