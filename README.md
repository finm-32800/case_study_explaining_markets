Case Study - Explaining Markets
===============================

The [Explaining Markets](https://explainingmarkets.ai) competition (Koijen
and Levy, Chicago Booth, with Optiver) sends every live earnings
announcement to a server you run. Within five minutes, you answer with a
number from 0 to 1: where the stock's next-day reaction will rank among the
quarter's announcements. The score is what your number adds to the earnings
surprise.

**This is a teaching example, not a competitive entry.** It shows how to
build an entry that uses no LLM: a data pipeline, a backtest, and a small
ridge regression, served through the organizers'
[starter](https://github.com/explaining-markets/starter-modal). It scores a
ΔR² of about 0.008 per quarter in the backtest; the leading live entries,
which read the announcement with language models, score about 0.2. The
starter on its own, with an OpenAI key, is already a working LLM entry.
This repository replaces its `predict` with one that needs no LLM, to show
the pipeline around it.

The case study is the capstone of FINM 32800 and uses the course's tools:

| Piece | Course week |
|---|---|
| CRSP and I/B/E/S from WRDS, the CIZ common-stock filter | HW 1 (weeks 1 to 2) |
| `doit` pipeline, committed cutoff dates, `uv` | weeks 3 and 5 |
| Point-in-time joins and publication lags | weeks 4 to 6, HW 3 |
| A nightly job on a schedule | HW 3's monitor, week 9's cron |
| A recorded backtest, a promoted model | week 9 |
| A deployed server (Modal) | week 9 |

The model reads nothing from the earnings call. Seven numbers per event,
all public before the announcement, go into a ridge regression. It beats a
random number in every one of 43 quarters, and it leaves room: an LLM
reading the call does far better, and is the subject of FINM 33200.

## How it works

`uv run doit` runs, in order:

1. **Pull** (`src/pull_crsp.py`, `src/pull_ibes.py`): CRSP daily and
   I/B/E/S actuals and surprises from WRDS, over the window committed in
   `src/settings.py`.
2. **Events** (`src/build_events.py`): one row per announcement, with the
   competition's knowledge cutoff, effective day, outcome (`car1`) and
   surprise.
3. **Features** (`src/features.py`): seven point-in-time features per event,
   each lagged by the publication lag of the source it will be served from.
4. **Backtest** (`src/backtest.py`): a walk-forward over 43 quarters for
   every model in `ARMS`, scored the organizers' way, with the results
   in `_output/backtest/`.
5. **Production model** (`src/train_production.py`): the chosen recipe,
   refit on every event, written to `_output/model/` as JSON with a manifest.
6. The three guides (`src/*_ipynb.py`) and the tests.

Not run by default:

- `uv run doit live_features`: the nightly job, from Compustat's daily
  prices (current to within days, where CRSP is two months behind).
- Deploying: see [serving/README.md](serving/README.md).

## Set up

```bash
uv sync
cp .env.example .env      # your WRDS username; the password is in ~/.pgpass, as in HW 1
uv run doit
```

The first build takes about five minutes, most of it the CRSP pull.
