"""Pull CRSP daily stock data from WRDS: the prices behind every feature and every outcome.

Two tables, both in the CIZ format used since HW 1:

- ``crsp_m_stock.dsf_v2``: one row per security and trading day. We keep the
  price return (``dlyretx``, the one the competition scores on), the total
  return, the closing price and its flag, and the market capitalization.
  Pulled one calendar year at a time into ``_data/crsp/dsf_<year>.parquet``,
  so a rerun resumes where it stopped.
- ``crsp_m_stock.stksecurityinfohist``: the security's history (ticker, share
  type, exchange), for the common-stock filter and the ticker each event is
  served under.

The window is ``PRICE_START_DATE`` to ``END_DATE`` in ``settings.py``:
committed constants, so every build of a commit pulls the same rows.

Publication lag: CRSP's daily file is updated monthly and runs about two
months behind. That is fine for a backtest and useless for serving a live
event, which is why the serving side uses a different price source
(``serving/README.md``). The lag is part of the design, not a bug to fix.

    python ./src/pull_crsp.py
"""

import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from settings import END_DATE, PRICE_START_DATE, config

DATA_DIR = Path(config("DATA_DIR"))
WRDS_USERNAME = config("WRDS_USERNAME")

DSF_COLUMNS = {
    "permno": "int32",
    "dlycaldt": "datetime64[ns]",
    "dlyretx": "float64",
    "dlyret": "float64",
    "dlyprc": "float32",
    "dlyprcflg": "category",
    "dlycap": "float64",
}
DSF_SAVED_COLUMNS = ["date" if c == "dlycaldt" else c for c in DSF_COLUMNS]


def dsf_years(start_date=PRICE_START_DATE, end_date=END_DATE):
    return list(range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1))


def dsf_path(year, data_dir=DATA_DIR):
    return Path(data_dir) / "crsp" / f"dsf_{year}.parquet"


def targets(data_dir=DATA_DIR):
    """Every file this script writes (the doit targets)."""
    return [
        *[dsf_path(y, data_dir) for y in dsf_years()],
        Path(data_dir) / "crsp" / "stksecurityinfohist.parquet",
    ]


def _connect():
    import wrds

    return wrds.Connection(wrds_username=WRDS_USERNAME)


def pull_dsf_year(db, year):
    start = max(pd.Timestamp(PRICE_START_DATE), pd.Timestamp(year, 1, 1)).date()
    end = min(pd.Timestamp(END_DATE), pd.Timestamp(year, 12, 31)).date()
    query = f"""
        SELECT {", ".join(DSF_COLUMNS)}
        FROM crsp_m_stock.dsf_v2
        WHERE dlycaldt BETWEEN %(start)s AND %(end)s
    """
    df = db.raw_sql(query, params={"start": start, "end": end}, date_cols=["dlycaldt"])
    df = df.astype(DSF_COLUMNS).rename(columns={"dlycaldt": "date"})
    return df.sort_values(["permno", "date"], ignore_index=True)


def _year_is_complete(path, year):
    """A saved year is complete if it has today's columns and reaches the end
    of the year (or END_DATE, for the last year)."""
    if not path.exists() or pq.read_schema(path).names != DSF_SAVED_COLUMNS:
        return False
    last = pd.read_parquet(path, columns=["date"])["date"].max()
    goal = min(pd.Timestamp(year, 12, 20), pd.Timestamp(END_DATE) - pd.Timedelta(days=7))
    return pd.notna(last) and last >= goal


def pull_security_info(db):
    query = """
        SELECT permno, permco, secinfostartdt, secinfoenddt, ticker, tradingsymbol,
            issuernm, primaryexch, securitytype, securitysubtype, sharetype,
            issuertype, usincflg, siccd
        FROM crsp_m_stock.stksecurityinfohist
        ORDER BY permno, secinfostartdt
    """
    df = db.raw_sql(query, date_cols=["secinfostartdt", "secinfoenddt"])
    df["permno"] = df["permno"].astype("int32")
    df["permco"] = df["permco"].astype("int32")
    df["siccd"] = pd.to_numeric(df["siccd"], errors="coerce").astype("Int32")
    return df


def load_dsf(columns=None, data_dir=DATA_DIR):
    """Every saved year of the daily file, concatenated."""
    frames = [pd.read_parquet(dsf_path(y, data_dir), columns=columns) for y in dsf_years()]
    return pd.concat(frames, ignore_index=True)


def load_security_info(data_dir=DATA_DIR):
    return pd.read_parquet(Path(data_dir) / "crsp" / "stksecurityinfohist.parquet")


if __name__ == "__main__":
    (DATA_DIR / "crsp").mkdir(parents=True, exist_ok=True)
    db = _connect()
    for year in dsf_years():
        path = dsf_path(year)
        if _year_is_complete(path, year):
            print(f"dsf_{year}: on disk, skipped")
            continue
        t0 = time.time()
        df = pull_dsf_year(db, year)
        df.to_parquet(path, index=False, compression="zstd", row_group_size=200_000)
        print(f"dsf_{year}: {len(df):,} rows to {df['date'].max():%Y-%m-%d} ({time.time() - t0:.0f}s)")
    info = pull_security_info(db)
    info.to_parquet(DATA_DIR / "crsp" / "stksecurityinfohist.parquet", index=False)
    print(f"stksecurityinfohist: {len(info):,} rows")
    db.close()
