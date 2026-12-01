"""The nightly job: today's feature table for the server, from a source that is current.

The backtest is built from CRSP, which runs about two months behind. A live
event needs prices from last week, so this job reads Compustat's daily
security file (``comp.secd`` on WRDS), which is current to within days, and
builds the same features the backtest used, with the same lag:

- **Price features** as of ``PRICE_LAG_DAYS`` trading days before today's
  close (the soonest an event's cutoff can be), with the same code
  (``features.daily_price_features``). If Compustat is staler than that, the
  job uses its latest day and says so.
- **History features** (the previous announcement's reaction and surprise)
  from the event table, which already holds every announcement through
  ``END_DATE``: for an announcement this quarter, the previous one is last
  quarter's, inside the table.

Two sources for one feature is a risk of **train-serve skew**: CRSP and
Compustat can disagree about a return. ``check_against_crsp`` measures the
disagreement on the days both cover; it is printed every run.

This is the one path in the project that reads today's date, so it is not a
default ``doit`` task: run it with ``uv run doit live_features``, nightly, on
a schedule (cron or launchd: WRDS's two-factor login rules out a fresh
GitHub Actions runner), then upload the table to the server's volume:

    uv run modal volume put em-features _output/live/live_features.parquet /live_features.parquet --force
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import build_events
import features
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
LIVE_DIR = OUTPUT_DIR / "live"
WRDS_USERNAME = config("WRDS_USERNAME")
#: Compustat exchange codes for NYSE, NYSE American, Nasdaq; issue type 0 is common stock.
EXCHANGES = (11, 12, 14)
HISTORY_DAYS = 420  # calendar days: enough for 252 trading days plus the lag


def pull_secd(today):
    import wrds

    start = today - timedelta(days=HISTORY_DAYS)
    query = f"""
        SELECT gvkey, iid, datadate, tic, prccd, ajexdi, cshoc
        FROM comp.secd
        WHERE datadate >= '{start}'
          AND ((tpci = '0' AND exchg IN {EXCHANGES}) OR tic = 'VTI')
    """
    db = wrds.Connection(wrds_username=WRDS_USERNAME)
    df = db.raw_sql(query, date_cols=["datadate"])
    db.close()
    return df


def secd_to_panel(secd):
    """Compustat daily rows as the panel ``features.daily_price_features`` expects.

    A security is a ticker here (the competition sends tickers); its price
    return is the change in the split-adjusted close, ``prccd / ajexdi``.
    """
    d = secd.dropna(subset=["prccd", "ajexdi"]).sort_values(["tic", "datadate"]).copy()
    d = d.drop_duplicates(["tic", "datadate"])
    d["adj"] = d["prccd"] / d["ajexdi"]
    d["dlyretx"] = d.groupby("tic")["adj"].pct_change()
    d["dlycap"] = d["prccd"] * d["cshoc"] / 1e3  # CRSP's dlycap is in thousands
    codes = {t: i for i, t in enumerate(sorted(d["tic"].unique()), start=1)}
    d["permno"] = d["tic"].map(codes).astype("int64")
    d = d.rename(columns={"datadate": "date"})
    return d[["permno", "tic", "date", "dlyretx", "dlycap"]], codes


def live_as_of(trading_days, today, lag_days=features.PRICE_LAG_DAYS):
    """The as-of day for an event whose cutoff is today's close.

    >>> days = pd.DatetimeIndex(pd.bdate_range("2026-11-02", periods=20))
    >>> live_as_of(days, date(2026, 11, 27)).date()
    datetime.date(2026, 11, 20)
    """
    days = trading_days[trading_days < pd.Timestamp(today)]
    # Today's session is the cutoff: it is not in the file yet, so it is
    # position len(days); the as-of day is lag_days sessions earlier.
    return days[max(len(days) - lag_days, 0)] if len(days) >= lag_days else days[-1]


def history_now(events, today, ibes_lag_days=features.IBES_LAG_DAYS):
    """Each ticker's history features for an announcement after today."""
    ev = events.sort_values(["crsp_ticker", "effective_date"])
    g = ev.groupby("crsp_ticker")
    last = g.tail(1).set_index("crsp_ticker")
    mean4 = g["car1"].apply(lambda s: s.tail(4).mean() if len(s) >= 2 else np.nan)
    published = last["event_dt"].dt.normalize() + pd.Timedelta(days=ibes_lag_days) <= pd.Timestamp(today)
    return pd.DataFrame({
        "prior_car1": last["car1"],
        "mean_car1_4": mean4,
        "prior_surprise": last["surprise"].where(published),
    })


def check_against_crsp(panel, codes):
    """Correlation of Compustat and CRSP daily returns on the days both have (skew check)."""
    import pull_crsp

    crsp = pull_crsp.load_dsf(columns=["permno", "date", "dlyretx"])
    info = build_events.load_events()[["permno", "crsp_ticker"]].drop_duplicates("permno")
    crsp = crsp.merge(info, on="permno").rename(columns={"crsp_ticker": "tic", "dlyretx": "crsp_ret"})
    m = panel.merge(crsp[["tic", "date", "crsp_ret"]], on=["tic", "date"]).dropna()
    if m.empty:
        return np.nan, 0
    return float(np.corrcoef(m["dlyretx"], m["crsp_ret"])[0, 1]), len(m)


def main(today=None):
    today = today or date.today()
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    secd = pull_secd(today)
    panel, codes = secd_to_panel(secd)
    if "VTI" not in codes:
        raise RuntimeError("VTI is not in comp.secd: the market leg of the run-up is missing")
    daily = features.daily_price_features(panel, market_permno=codes["VTI"])
    trading_days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    as_of = live_as_of(trading_days, today)
    staleness = len(trading_days[trading_days > as_of])
    if trading_days[-1] < as_of:
        print(f"[WARN] Compustat ends {trading_days[-1]:%Y-%m-%d}, before the as-of day")
    px = daily[daily["date"] == as_of].merge(panel[["permno", "tic"]].drop_duplicates(), on="permno")
    px = px.set_index("tic")[features.PRICE_FEATURES]
    hist = history_now(build_events.load_events(), today)
    table = px.join(hist, how="left").reset_index().rename(columns={"tic": "ticker"})
    table["as_of"] = as_of
    table["built_on"] = pd.Timestamp(today)
    table.to_parquet(LIVE_DIR / "live_features.parquet", index=False)
    corr, n = check_against_crsp(panel, codes)
    print(f"live features: {len(table):,} tickers as of {as_of:%Y-%m-%d} "
          f"({staleness} sessions of Compustat after it); "
          f"Compustat vs CRSP daily returns: correlation {corr:.4f} on {n:,} stock-days")


if __name__ == "__main__":
    main()
