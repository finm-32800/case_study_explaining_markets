"""Build the event table: one row per earnings announcement, in the competition's terms.

A simplified rebuild of the organizers' archive from I/B/E/S and CRSP. Each
row is one quarterly earnings announcement by a U.S. common stock, from
``START_DATE`` to ``END_DATE``, with the competition's timing fields and its
two scored quantities:

- ``event_dt``: when the announcement was made, in New York time (I/B/E/S
  ``anndats`` and ``anntims``).
- ``cutoff_date``: the trading day whose 16:00 close is the **knowledge
  cutoff**, the last close strictly before the announcement. Nothing dated
  after it may be used to predict this event.
- ``effective_date``: the trading day whose return is scored: the
  announcement's own day if it came before the 16:00 close, else the next
  trading day.
- ``car1``: the scored outcome. The stock's price return (CRSP ``dlyretx``)
  on the effective day minus the return of the Vanguard Total Stock Market
  ETF (VTI, PERMNO 90878) that day. The organizers rank it within the
  calendar quarter.
- ``surprise``: the control. Actual EPS minus the consensus just before the
  announcement (I/B/E/S ``surpsumu``), divided by the price at the cutoff.
  The score measures what a prediction adds *beyond* the surprise.

What is simplified, against the organizers' archive (Koijen and Levy 2026)
and the instructor's full rebuild:

- The event time is the press release time from I/B/E/S, not the earnings
  call time from Capital IQ.
- The universe is every U.S.-listed ordinary common stock with an I/B/E/S
  surprise. The organizers also require a Capital IQ transcript, so their
  universe is about half the size.
- The surprise comes from I/B/E/S, not Benzinga.

None of this changes the lesson. The timing rules are the organizers'
(their paper, equation 5), ported from the instructor's rebuild.

    python ./src/build_events.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import pull_crsp
import pull_ibes
from settings import END_DATE, START_DATE, config

DATA_DIR = Path(config("DATA_DIR"))
EVENTS_PATH = DATA_DIR / "events.parquet"
TRADING_DAYS_PATH = DATA_DIR / "trading_days.parquet"

#: VTI, the market leg of ``car1`` (the organizers' benchmark).
MARKET_PERMNO = 90878
CLOSE = pd.Timedelta(hours=16)  # the 16:00 ET close

#: CRSP's classic common-stock filter, in the CIZ codes. Operating companies'
#: ordinary common shares on NYSE, NYSE American, or Nasdaq; any incorporation.
COMMON_STOCK = {
    "securitytype": {"EQTY"},
    "securitysubtype": {"COM"},
    "sharetype": {"NS"},
    "issuertype": {"CORP", "ACOR"},
    "primaryexch": {"N", "A", "Q"},
}


def parse_event_datetime(anndats, anntims):
    """Announcement date and time (New York) as one naive timestamp.

    ``anntims`` arrives either as 'HH:MM:SS' or as seconds after midnight.
    A missing time or exactly midnight means I/B/E/S does not know the time;
    those events get NaT and are dropped, since the cutoff cannot be placed.

    >>> parse_event_datetime(pd.Series(pd.to_datetime(["2024-05-02"])), pd.Series(["16:30:00"]))[0]
    Timestamp('2024-05-02 16:30:00')
    >>> bool(parse_event_datetime(pd.Series(pd.to_datetime(["2024-05-02"])), pd.Series([0])).isna()[0])
    True
    """
    t = pd.Series(anntims).reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(t):
        delta = pd.to_timedelta(pd.to_numeric(t), unit="s")
    else:
        delta = pd.to_timedelta(t.astype("string"), errors="coerce")
    dt = pd.Series(anndats).reset_index(drop=True) + delta
    dt[(delta.isna()) | (delta == pd.Timedelta(0))] = pd.NaT
    return dt


def cutoff_and_effective(event_dt, trading_days):
    """The knowledge-cutoff day and the effective day of each event.

    ``cutoff_date``: the last trading day whose 16:00 close is strictly before
    the event. ``effective_date``: the event's day if it is a trading day and
    the event is strictly before 16:00, else the next trading day.

    >>> days = pd.DatetimeIndex(["2024-05-01", "2024-05-02", "2024-05-03"])
    >>> ev = pd.Series(pd.to_datetime(["2024-05-02 08:00", "2024-05-02 16:30"]))
    >>> cut, eff = cutoff_and_effective(ev, days)
    >>> [str(d.date()) for d in cut], [str(d.date()) for d in eff]
    (['2024-05-01', '2024-05-02'], ['2024-05-02', '2024-05-03'])
    """
    days = pd.DatetimeIndex(trading_days)
    day = event_dt.dt.normalize()
    pos = days.searchsorted(day.values, side="left")
    in_range = pos < len(days)
    is_trading = np.zeros(len(day), dtype=bool)
    is_trading[in_range] = days[pos[in_range]] == day.values[in_range]
    after_close = (event_dt > day + CLOSE).values
    before_close = (event_dt < day + CLOSE).values

    def at(p):
        p = np.asarray(p)
        out = np.full(len(p), np.datetime64("NaT"), dtype="datetime64[ns]")
        ok = (p >= 0) & (p < len(days))
        out[ok] = days.values[p[ok]]
        return out

    cut = np.where(is_trading & after_close, day.values, at(pos - 1))
    nxt = at(days.searchsorted(day.values, side="right"))
    eff = np.where(is_trading & before_close, day.values, nxt)
    cut = pd.Series(cut, index=event_dt.index)
    eff = pd.Series(eff, index=event_dt.index)
    cut[event_dt.isna()] = pd.NaT
    eff[event_dt.isna()] = pd.NaT
    return cut, eff


def link_permno(events, link):
    """The CRSP PERMNO of each I/B/E/S ticker on the announcement date (best link score).

    WRDS rebuilds the link table now and then, and every link still open when
    it was built ends on the build date (2025-12-31 in the copy of
    November 2026). Those links are treated as still open; otherwise every
    event after the build date would be dropped. The link table has a
    publication lag of its own.
    """
    link = link.copy()
    link.loc[link["edate"] == link["edate"].max(), "edate"] = pd.Timestamp(END_DATE)
    m = events[["row", "ticker", "anndats"]].merge(link, on="ticker", how="inner")
    m = m[(m["sdate"] <= m["anndats"]) & (m["anndats"] <= m["edate"])]
    m = m.sort_values(["row", "score"]).drop_duplicates("row")
    return events.merge(m[["row", "permno"]], on="row", how="inner")


def security_on_date(events, info, date_col):
    """Attach the CRSP security record (ticker, codes) valid on ``date_col``."""
    m = events[["row", "permno", date_col]].merge(info, on="permno", how="inner")
    m = m[(m["secinfostartdt"] <= m[date_col]) & (m[date_col] <= m["secinfoenddt"])]
    m = m.drop_duplicates("row")
    keep = ["row", "ticker", "issuernm", "siccd", *COMMON_STOCK]
    return events.merge(m[keep].rename(columns={"ticker": "crsp_ticker"}), on="row", how="left")


def is_common_stock(df):
    ok = pd.Series(True, index=df.index)
    for col, allowed in COMMON_STOCK.items():
        ok &= df[col].isin(allowed)
    return ok


def build_events():
    actuals = pull_ibes.load_actuals()
    surprises = pull_ibes.load_surprises()
    link = pull_ibes.load_link()
    info = pull_crsp.load_security_info()
    dsf = pull_crsp.load_dsf(columns=["permno", "date", "dlyretx", "dlyprc", "dlycap"])

    trading_days = pd.DatetimeIndex(np.sort(dsf["date"].unique()))
    pd.DataFrame({"date": trading_days}).to_parquet(TRADING_DAYS_PATH, index=False)

    ev = actuals.dropna(subset=["anndats"]).copy()
    ev = ev[(ev["anndats"] >= START_DATE) & (ev["anndats"] <= END_DATE)]
    ev = ev.sort_values(["ticker", "anndats", "pends"]).drop_duplicates(["ticker", "anndats"], keep="last")
    ev = ev.reset_index(drop=True)
    ev["event_dt"] = parse_event_datetime(ev["anndats"], ev["anntims"])
    ev = ev.dropna(subset=["event_dt"]).reset_index(drop=True)
    ev["cutoff_date"], ev["effective_date"] = cutoff_and_effective(ev["event_dt"], trading_days)
    ev = ev.dropna(subset=["cutoff_date", "effective_date"])
    ev["row"] = np.arange(len(ev))

    ev = link_permno(ev, link)
    ev = security_on_date(ev, info, "effective_date")
    ev = ev[is_common_stock(ev)].copy()

    # The outcome: the stock's and VTI's price returns on the effective day.
    px = dsf.rename(columns={"date": "effective_date"})
    ev = ev.merge(px[["permno", "effective_date", "dlyretx"]], on=["permno", "effective_date"], how="inner")
    mkt = px.loc[px["permno"] == MARKET_PERMNO, ["effective_date", "dlyretx"]].rename(
        columns={"dlyretx": "r_m"}
    )
    ev = ev.merge(mkt, on="effective_date", how="inner")
    ev["car1"] = ev["dlyretx"] - ev["r_m"]

    # The control: (actual - consensus) / price at the cutoff close.
    price = px[["permno", "effective_date", "dlyprc"]].rename(
        columns={"effective_date": "cutoff_date", "dlyprc": "cutoff_price"}
    )
    ev = ev.merge(price, on=["permno", "cutoff_date"], how="left")
    sur = surprises.drop_duplicates(["ticker", "anndats"])[["ticker", "anndats", "actual", "surpmean"]]
    ev = ev.merge(sur, on=["ticker", "anndats"], how="left")
    ev["surprise"] = (ev["actual"] - ev["surpmean"]) / ev["cutoff_price"].abs()

    ev = ev.dropna(subset=["car1", "surprise"])
    ev = ev[np.isfinite(ev["surprise"])]
    # One event per stock and effective day (a firm that reports twice in a day is rare).
    ev = ev.sort_values(["permno", "effective_date", "event_dt"]).drop_duplicates(
        ["permno", "effective_date"], keep="first"
    )
    ev["quarter"] = ev["effective_date"].dt.to_period("Q").astype(str)
    ev["event_id"] = ev["permno"].astype(str) + "_" + ev["effective_date"].dt.strftime("%Y%m%d")

    cols = [
        "event_id", "quarter", "permno", "crsp_ticker", "ibes_ticker", "issuernm", "siccd",
        "pends", "event_dt", "cutoff_date", "effective_date", "car1", "surprise",
    ]
    ev = ev.rename(columns={"ticker": "ibes_ticker"})
    return ev[cols].sort_values(["effective_date", "permno"]).reset_index(drop=True)


def load_events(data_dir=DATA_DIR):
    return pd.read_parquet(Path(data_dir) / "events.parquet")


def load_trading_days(data_dir=DATA_DIR):
    return pd.DatetimeIndex(pd.read_parquet(Path(data_dir) / "trading_days.parquet")["date"])


if __name__ == "__main__":
    events = build_events()
    events.to_parquet(EVENTS_PATH, index=False)
    by_q = events.groupby("quarter").size()
    print(f"{len(events):,} events, {by_q.index.min()} to {by_q.index.max()}, "
          f"{by_q.median():.0f} a quarter (median)")
