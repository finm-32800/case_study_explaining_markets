"""Point-in-time features: what was public at each event's knowledge cutoff, minus the lag.

Every feature here is built the way it will be served. For each event:

1. Start from the **knowledge cutoff** (``cutoff_date``, the last close
   before the announcement).
2. Step back by the **publication lag** of the source the feature will be
   served from. Prices are served from a source that runs a few days behind
   (``PRICE_LAG_DAYS`` trading days); I/B/E/S, through WRDS, runs a month or
   two behind (``IBES_LAG_DAYS`` calendar days).
3. Take the latest value at or before that date (an **as-of join**).

The backtest therefore uses exactly the delay the live model will face. If the
backtest used fresher data than serving can, it would score a model that never
runs: that gap is **train-serve skew**.

The features (all known before the cutoff, by construction):

=================  ==========================================================
``xret_252``       12-month run-up: the stock's compounded price return over
                   the 252 trading days ending at the as-of date, minus VTI's
``xret_21``        1-month run-up, the same over 21 trading days
``log_cap``        log market capitalization at the as-of date
``vol_63``         standard deviation of daily returns over 63 trading days
``prior_car1``     the stock's ``car1`` at its previous announcement
``mean_car1_4``    the mean ``car1`` over its previous four announcements
``prior_surprise`` the previous announcement's surprise, if I/B/E/S would have
                   published it ``IBES_LAG_DAYS`` before the cutoff
=================  ==========================================================

The lags are parameters, so the backtest can ask what a fresher source would
be worth (``backtest.py`` runs a lag sweep).

    python ./src/features.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import build_events
import pull_crsp
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
FEATURES_PATH = DATA_DIR / "features.parquet"

#: Trading days between the cutoff and the last price the live source has.
PRICE_LAG_DAYS = 5
#: Calendar days between an announcement and its appearance in WRDS's I/B/E/S.
IBES_LAG_DAYS = 60
#: The lag sweep, in trading days: same day, a week, a month, two months (CRSP).
PRICE_LAGS = (0, 5, 21, 42)

PRICE_FEATURES = ["xret_252", "xret_21", "log_cap", "vol_63"]
HISTORY_FEATURES = ["prior_car1", "mean_car1_4", "prior_surprise"]
ALL_FEATURES = PRICE_FEATURES + HISTORY_FEATURES


def daily_price_features(dsf, market_permno=build_events.MARKET_PERMNO):
    """Trailing price features for every stock and day, from cumulative sums.

    One pass over the panel: cumulative log returns give any window's
    compounded return as a difference, and cumulative sums of r and r^2 give
    the window's variance. A window that would reach back past the stock's
    first day is left empty.

    >>> d = pd.DataFrame({"permno": [1] * 30 + [9] * 30,
    ...                   "date": list(pd.bdate_range("2024-01-01", periods=30)) * 2,
    ...                   "dlyretx": [0.01] * 30 + [0.0] * 30, "dlycap": [100.0] * 60})
    >>> out = daily_price_features(d, market_permno=9)
    >>> round(float(out.loc[(out.permno == 1)].iloc[-1]["xret_21"]), 4)
    0.2324
    """
    d = dsf[["permno", "date", "dlyretx", "dlycap"]].sort_values(["permno", "date"]).reset_index(drop=True)
    r = d["dlyretx"].fillna(0.0).clip(-0.95, 10).to_numpy()
    lr = np.log1p(r)
    perm = d["permno"].to_numpy()
    cs = np.cumsum(lr)
    cs1 = np.cumsum(r)
    cs2 = np.cumsum(r * r)

    def window(arr, n):
        out = np.full(len(arr), np.nan)
        same = np.zeros(len(arr), dtype=bool)
        same[n:] = perm[n:] == perm[:-n]
        out[n:] = arr[n:] - arr[:-n]
        out[~same] = np.nan
        return out

    out = d[["permno", "date"]].copy()
    out["ret_252"] = np.expm1(window(cs, 252))
    out["ret_21"] = np.expm1(window(cs, 21))
    s1, s2 = window(cs1, 63), window(cs2, 63)
    out["vol_63"] = np.sqrt(np.maximum(s2 / 63 - (s1 / 63) ** 2, 0.0))
    out["log_cap"] = np.log(d["dlycap"].where(d["dlycap"] > 0))

    mkt = out.loc[out["permno"] == market_permno, ["date", "ret_252", "ret_21"]]
    out = out.merge(mkt.rename(columns={"ret_252": "m_252", "ret_21": "m_21"}), on="date", how="left")
    out["xret_252"] = out["ret_252"] - out["m_252"]
    out["xret_21"] = out["ret_21"] - out["m_21"]
    return out[["permno", "date", *PRICE_FEATURES]]


def as_of_dates(cutoff_dates, trading_days, lag_days):
    """The trading day ``lag_days`` before each cutoff day.

    >>> days = pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=10))
    >>> as_of_dates(pd.Series([days[5]]), days, 2)[0]
    Timestamp('2024-01-04 00:00:00')
    """
    pos = trading_days.searchsorted(pd.DatetimeIndex(cutoff_dates), side="left") - lag_days
    pos = np.clip(pos, 0, len(trading_days) - 1)
    return pd.Series(trading_days[pos], index=cutoff_dates.index)


def price_features_as_of(events, daily, trading_days, lag_days):
    """Each event's price features at its cutoff minus ``lag_days`` (as-of, per stock)."""
    left = events[["event_id", "permno"]].copy()
    left["as_of"] = as_of_dates(events["cutoff_date"], trading_days, lag_days)
    left = left.sort_values("as_of")
    right = daily.rename(columns={"date": "as_of"}).sort_values("as_of")
    m = pd.merge_asof(left, right, on="as_of", by="permno", direction="backward",
                      tolerance=pd.Timedelta(days=10))
    return m.set_index("event_id")[PRICE_FEATURES]


def history_features(events, price_lag_days, ibes_lag_days, trading_days):
    """The stock's own earnings history, as known at each cutoff.

    A previous announcement's reaction (``car1``) is a price, so it is known
    once its effective day is ``price_lag_days`` before the cutoff. Its
    surprise comes from I/B/E/S, which WRDS publishes about ``ibes_lag_days``
    after the announcement.
    """
    ev = events.sort_values(["permno", "effective_date"]).reset_index(drop=True)
    as_of = as_of_dates(ev["cutoff_date"], trading_days, price_lag_days)
    g = ev.groupby("permno", sort=False)
    prev_car1 = g["car1"].shift(1)
    prev_eff = g["effective_date"].shift(1)
    prev_ann = g["event_dt"].shift(1).dt.normalize()
    prev_sur = g["surprise"].shift(1)
    mean4 = g["car1"].transform(lambda s: s.shift(1).rolling(4, min_periods=2).mean())

    out = pd.DataFrame(index=ev["event_id"])
    known = (prev_eff <= as_of).to_numpy()
    out["prior_car1"] = np.where(known, prev_car1, np.nan)
    out["mean_car1_4"] = np.where(known, mean4, np.nan)
    published = (prev_ann + pd.Timedelta(days=ibes_lag_days) <= ev["cutoff_date"]).to_numpy()
    out["prior_surprise"] = np.where(published, prev_sur, np.nan)
    return out


def build_features(price_lags=PRICE_LAGS):
    """One table: every event, every feature, for each price lag in the sweep."""
    events = build_events.load_events()
    trading_days = build_events.load_trading_days()
    dsf = pull_crsp.load_dsf(columns=["permno", "date", "dlyretx", "dlycap"])
    keep = set(events["permno"]) | {build_events.MARKET_PERMNO}
    dsf = dsf[dsf["permno"].isin(keep)]
    daily = daily_price_features(dsf)

    frames = []
    for lag in price_lags:
        f = price_features_as_of(events, daily, trading_days, lag).join(
            history_features(events, lag, IBES_LAG_DAYS, trading_days)
        )
        f["price_lag"] = lag
        frames.append(f.reset_index())
    return pd.concat(frames, ignore_index=True)


def load_features(price_lag=PRICE_LAG_DAYS, data_dir=DATA_DIR):
    f = pd.read_parquet(Path(data_dir) / "features.parquet")
    return f[f["price_lag"] == price_lag].drop(columns="price_lag").reset_index(drop=True)


if __name__ == "__main__":
    feats = build_features()
    feats.to_parquet(FEATURES_PATH, index=False)
    base = feats[feats["price_lag"] == PRICE_LAG_DAYS]
    print(f"{len(base):,} events with features; coverage:")
    print(base[ALL_FEATURES].notna().mean().round(3).to_string())
