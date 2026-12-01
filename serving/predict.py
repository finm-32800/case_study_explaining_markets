"""The served model: the case study's ridge, looked up from a nightly feature table.

This file replaces ``predict.py`` in a clone of the organizers' starter
(github.com/explaining-markets/starter-modal); keep their original as
``starter_predict.py`` next to it. ``serving/README.md`` has the steps.

What happens when an event arrives (inside the starter's 5-minute window):

1. Look the ticker up in ``live_features.parquet``, the table the nightly job
   (``src/build_live_features.py``) wrote: every feature as of the last price
   it had, already lagged the way the backtest lagged it.
2. Rank each feature against the training quantiles in ``model.json`` and
   apply the ridge coefficients. Same transform, same numbers as the backtest.
3. Optionally, average with the starter's LLM score (``EM_LLM_WEIGHT``).
4. Anything that fails (a ticker not in the table, a missing file) answers
   0.5. A missed event is imputed at your own mean and adds nothing; a crash
   is never better than 0.5.

Nothing here reads the event's bundle unless the LLM blend is on: the model's
inputs were all public before the cutoff, so they are ready before the event.
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

NEUTRAL = 0.5
#: Where the model and the feature table are mounted in the container
#: (``modal_app.py``: the image carries ``model/``, the volume ``/features``).
MODEL_PATH = Path(os.environ.get("EM_MODEL_PATH", "/root/model/model.json"))
FEATURES_PATH = Path(os.environ.get("EM_FEATURES_PATH", "/features/live_features.parquet"))
#: Weight on the starter's LLM score, 0 to 1. Zero (the default) never calls a model.
LLM_WEIGHT = float(os.environ.get("EM_LLM_WEIGHT", "0") or 0)


@lru_cache(maxsize=1)
def load_model() -> dict:
    return json.loads(MODEL_PATH.read_text())


def load_features() -> dict[str, dict]:
    """ticker -> feature values. Read on every event: the nightly job replaces the file."""
    import pandas as pd

    df = pd.read_parquet(FEATURES_PATH)
    return df.set_index("ticker").to_dict(orient="index")


def score(model: dict, values: dict) -> float:
    """Ridge on features ranked against the training quantiles (as ``train_production.predict_one``)."""
    z = model["intercept"]
    for c in model["features"]:
        x = values.get(c)
        ref = np.asarray(model["reference"][c])
        if x is None or not math.isfinite(x) or len(ref) == 0:
            continue
        z += model["coef"][c] * (np.searchsorted(ref, x, side="right") / len(ref) - 0.5)
    return float(z)


def to_percentile(z: float) -> float:
    """The ridge predicts a rank near 0.5; keep it inside (0, 1)."""
    return min(max(z, 0.01), 0.99) if math.isfinite(z) else NEUTRAL


def llm_score(event: dict, ticker: str) -> float | None:
    """The organizers' one-call LLM percentile, if a key is configured."""
    if LLM_WEIGHT <= 0 or not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        import httpx

        from starter_predict import SUMMARY_TIMEOUT_SECONDS, _ask_llm

        bundle = httpx.get(event["information_url"], timeout=SUMMARY_TIMEOUT_SECONDS).json()
        return float(_ask_llm(summary=bundle, ticker=ticker, event_type=event["event_type"]))
    except Exception as exc:  # the LLM is optional: never let it cost a prediction
        print(f"[WARN] LLM score failed for {ticker}: {type(exc).__name__}: {exc}", flush=True)
        return None


def predict(event: dict) -> list[dict]:
    try:
        model, table = load_model(), load_features()
    except Exception as exc:
        print(f"[ERROR] model or features missing: {exc}", flush=True)
        model, table = None, {}

    out = []
    for asset in event.get("focal_assets") or []:
        ticker = asset.get("identifier_value")
        value, source = NEUTRAL, "neutral"
        if model is not None and ticker in table:
            value, source = to_percentile(score(model, table[ticker])), "model"
        llm = llm_score(event, ticker)
        if llm is not None:
            value, source = (1 - LLM_WEIGHT) * value + LLM_WEIGHT * llm, source + "+llm"
        print(json.dumps({"event_id": event.get("event_id"), "ticker": ticker,
                          "prediction": round(value, 4), "source": source}), flush=True)
        out.append({"identifier_value": ticker, "predicted_percentile": value})
    return out
