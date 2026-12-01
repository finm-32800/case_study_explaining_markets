"""Every figure the guides show, drawn from the pipeline's outputs.

The guides call these and display the result; nothing here reads WRDS or
fits a model. All figures are matplotlib, so they render the same in the
textbook, in the HTML export, and in a notebook.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2563eb"
WARM = "#d97706"
GOOD = "#059669"

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "font.size": 10,
})


def events_per_quarter(events, ax=None):
    """Bar chart: how many scored events each calendar quarter has."""
    counts = events.groupby("quarter").size()
    ax = ax or plt.subplots(figsize=(9, 3.2))[1]
    x = np.arange(len(counts))
    ax.bar(x, counts.values, color=ACCENT, width=0.8)
    ticks = [i for i, q in enumerate(counts.index) if q.endswith("Q1")]
    ax.set_xticks(ticks, [counts.index[i][:4] for i in ticks])
    ax.set_ylabel("events")
    ax.set_title("Earnings announcements in the event table, by quarter")
    return ax


def reaction_spread(events, ax=None):
    """Histogram of car1, clipped at ±20%: what the competition asks you to rank."""
    ax = ax or plt.subplots(figsize=(6, 3.2))[1]
    ax.hist(events["car1"].clip(-0.2, 0.2) * 100, bins=80, color=ACCENT, alpha=0.85)
    ax.set_xlabel("next-day return minus VTI (%, clipped at ±20)")
    ax.set_ylabel("events")
    ax.set_title("Reactions to earnings announcements")
    return ax


def arm_bars(summary, arms, labels=None, title="Mean score by model", ax=None, highlight=None):
    """Horizontal bars of mean delta R2 with ±2 standard errors."""
    s = summary.loc[arms]
    ax = ax or plt.subplots(figsize=(7, 0.45 * len(arms) + 1.2))[1]
    y = np.arange(len(arms))[::-1]
    colors = [GOOD if a == highlight else ACCENT for a in arms]
    ax.barh(y, s["mean_delta_r2"] * 100, xerr=2 * s["se"] * 100, color=colors,
            error_kw={"ecolor": MUTED, "capsize": 3})
    ax.set_yticks(y, [labels.get(a, a) if labels else a for a in arms])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("mean ΔR² per quarter (percentage points), ±2 s.e.")
    ax.set_title(title)
    return ax


def quarterly_scores(quarterly, arm, ax=None):
    """The score of one arm, quarter by quarter."""
    q = quarterly[quarterly["arm"] == arm].reset_index(drop=True)
    ax = ax or plt.subplots(figsize=(9, 3.2))[1]
    vals = q["delta_r2"] * 100
    ax.bar(np.arange(len(q)), vals, color=np.where(vals >= 0, ACCENT, WARM), width=0.8)
    ax.axhline(vals.mean(), color=INK, lw=1, ls="--", label=f"mean {vals.mean():.2f}")
    ticks = [i for i, x in enumerate(q["quarter"]) if x.endswith("Q1")]
    ax.set_xticks(ticks, [q["quarter"][i][:4] for i in ticks])
    ax.set_ylabel("ΔR² (percentage points)")
    ax.set_title(f"Walk-forward score each quarter: {arm}")
    ax.legend(frameon=False)
    return ax


def lag_sweep(summary, lag_arms, ax=None):
    """Mean score against the price lag: what fresher data is worth."""
    lags = [int(a.removeprefix("ridge_all_lag")) if "lag" in a else 5 for a in lag_arms]
    s = summary.loc[lag_arms]
    order = np.argsort(lags)
    lags = np.array(lags)[order]
    m = s["mean_delta_r2"].to_numpy()[order] * 100
    e = 2 * s["se"].to_numpy()[order] * 100
    ax = ax or plt.subplots(figsize=(6, 3.4))[1]
    ax.errorbar(lags, m, yerr=e, fmt="o-", color=ACCENT, ecolor=MUTED, capsize=3)
    ax.set_xticks(lags)
    ax.set_xlabel("price lag (trading days before the cutoff)")
    ax.set_ylabel("mean ΔR² (pp), ±2 s.e.")
    ax.set_title("The cost of stale prices")
    return ax


def coefficients(model, ax=None):
    """The production ridge's coefficients (features are centered percentiles)."""
    coef = pd.Series(model["coef"]).sort_values()
    ax = ax or plt.subplots(figsize=(6, 3.2))[1]
    ax.barh(coef.index, coef.values, color=np.where(coef.values >= 0, ACCENT, WARM))
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("coefficient (change in predicted rank, bottom to top of the feature)")
    ax.set_title("What the production model learned")
    return ax


def noise_by_sample_size(sizes, sds, ax=None):
    """The standard deviation of one quarter's score against its number of events."""
    ax = ax or plt.subplots(figsize=(6, 3.4))[1]
    ax.plot(sizes, np.asarray(sds) * 100, "o-", color=ACCENT)
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.set_xlabel("events scored")
    ax.set_ylabel("s.d. of ΔR² (pp)")
    ax.set_title("How noisy is one leaderboard?")
    return ax
