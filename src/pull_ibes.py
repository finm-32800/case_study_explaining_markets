"""Pull I/B/E/S earnings announcements and surprises from WRDS, and the link to CRSP.

Three tables:

- ``ibes.actu_epsus``: every quarterly EPS actual, with the announcement date
  and time (``anndats``, ``anntims``). This is the event calendar.
- ``ibes.surpsumu``: I/B/E/S's own surprise file, the actual next to the
  consensus just before the announcement (``surpmean``). The competition
  controls for the surprise; we rebuild it from here.
- ``wrdsapps_link_crsp_ibes.ibcrsphist``: the I/B/E/S ticker to CRSP PERMNO
  link, with the dates each link is valid.

The surprise file is not a clean copy of what the organizers use (they take
EPS and consensus from Benzinga), so our surprise is an approximation. It is
close enough to show how the score works.

Publication lag: WRDS updates I/B/E/S monthly. An announcement can take a
month or two to appear in the copy you can query. A feature built from
I/B/E/S must assume that lag (see ``features.py``).

    python ./src/pull_ibes.py
"""

from pathlib import Path

import pandas as pd

from settings import END_DATE, PRICE_START_DATE, config

DATA_DIR = Path(config("DATA_DIR"))
WRDS_USERNAME = config("WRDS_USERNAME")

IBES_DIR = DATA_DIR / "ibes"


def targets(data_dir=DATA_DIR):
    d = Path(data_dir) / "ibes"
    return [d / "actuals.parquet", d / "surprises.parquet", d / "ibes_crsp_link.parquet"]


def _connect():
    import wrds

    return wrds.Connection(wrds_username=WRDS_USERNAME)


def pull_actuals(db):
    query = f"""
        SELECT ticker, oftic, cname, pends, anndats, anntims, value
        FROM ibes.actu_epsus
        WHERE measure = 'EPS' AND pdicity = 'QTR' AND usfirm = 1
          AND anndats BETWEEN '{PRICE_START_DATE}' AND '{END_DATE}'
    """
    return db.raw_sql(query, date_cols=["pends", "anndats"])


def pull_surprises(db):
    query = f"""
        SELECT ticker, oftic, anndats, pyear, pmon, actual, surpmean, surpstdev
        FROM ibes.surpsumu
        WHERE measure = 'EPS' AND fiscalp = 'QTR' AND usfirm = 1
          AND anndats BETWEEN '{PRICE_START_DATE}' AND '{END_DATE}'
    """
    return db.raw_sql(query, date_cols=["anndats"])


def pull_link(db):
    query = """
        SELECT ticker, permno, sdate, edate, score
        FROM wrdsapps_link_crsp_ibes.ibcrsphist
        WHERE permno IS NOT NULL
    """
    df = db.raw_sql(query, date_cols=["sdate", "edate"])
    df["permno"] = df["permno"].astype("int32")
    return df


def load_actuals(data_dir=DATA_DIR):
    return pd.read_parquet(Path(data_dir) / "ibes" / "actuals.parquet")


def load_surprises(data_dir=DATA_DIR):
    return pd.read_parquet(Path(data_dir) / "ibes" / "surprises.parquet")


def load_link(data_dir=DATA_DIR):
    return pd.read_parquet(Path(data_dir) / "ibes" / "ibes_crsp_link.parquet")


if __name__ == "__main__":
    IBES_DIR.mkdir(parents=True, exist_ok=True)
    db = _connect()
    for name, fn in [("actuals", pull_actuals), ("surprises", pull_surprises), ("ibes_crsp_link", pull_link)]:
        df = fn(db)
        df.to_parquet(IBES_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows")
    db.close()
