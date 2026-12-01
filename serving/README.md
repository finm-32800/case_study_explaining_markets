# Serving the model on Modal

The competition sends each earnings event to a web address you own, and you
answer within five minutes. The organizers' starter,
[explaining-markets/starter-modal](https://github.com/explaining-markets/starter-modal),
does all of the plumbing: it verifies the signature, acknowledges the event
within 20 seconds, runs `predict(event)` in a separate container, and posts
the answer. You change one file.

This folder holds our version of that file and nothing else. The plumbing
stays the organizers'.

## The pieces

| Piece | Where | When it runs |
|---|---|---|
| The research pipeline | `uv run doit` in this repo | When you change the recipe or move `END_DATE` |
| The model | `_output/model/model.json` (+ `manifest.json`) | Written by `doit`; promoted by hand |
| The nightly feature table | `uv run doit live_features` | Every night, on a schedule |
| The server | a clone of `starter-modal`, with `serving/predict.py` | Always on; deployed by hand |

## Set up once

```bash
git clone https://github.com/explaining-markets/starter-modal em-server
cd em-server
mv predict.py starter_predict.py          # keep the organizers' LLM call, for the optional blend
cp ../case_study_explaining_markets/serving/predict.py predict.py
mkdir model && cp ../case_study_explaining_markets/_output/model/*.json model/
uv add numpy pandas pyarrow
uv run modal setup                         # once per machine
uv run modal volume create em-features
```

Then edit two lines of `modal_app.py`, where the image and the function are
defined, so the container carries the model and mounts the feature table:

```python
image = (
    modal.Image.debian_slim()
    .pip_install("fastapi[standard]", "httpx", "openai", "pydantic", "numpy", "pandas", "pyarrow")
    .add_local_python_source("explaining_markets", "predict", "starter_predict")
    .add_local_dir("model", remote_path="/root/model")
)
features = modal.Volume.from_name("em-features")

@app.function(image=image, secrets=secrets, timeout=600, retries=0,
              volumes={"/features": features})
def predict_and_submit(event: dict, webhook_id: str | None = None):
    ...
```

Put your portal credentials in `.env` (the starter's README, steps 2 and 3),
then deploy and paste the URL it prints into the portal:

```bash
uv run modal deploy modal_app.py
```

## Every night

```bash
cd case_study_explaining_markets
uv run doit live_features
uv run --group serve modal volume put em-features _output/live/live_features.parquet /live_features.parquet --force
```

The server reads the table on every event, so a new table takes effect
without a redeploy. Run the two lines from `cron` or `launchd` on a machine
that can log in to WRDS.

## Promoting a new model

1. Change the recipe, run `uv run doit`, and compare the runs in MLflow
   (`uv run mlflow ui --backend-store-uri sqlite:///_output/mlflow.db`).
2. If the new recipe wins by more than the noise (the third guide), copy
   `_output/model/*.json` into the server's `model/` folder, commit, and
   redeploy. Write down what changed in the competition portal's model card.
3. A redeploy changes only the events that have not been answered yet. The
   first answer to each event is the one scored.

## Adding an LLM

Set `OPENAI_API_KEY` in the server's `.env` and `EM_LLM_WEIGHT=0.5` (any
weight from 0 to 1). The server then also asks the organizers' one-call LLM
for a percentile and averages the two. A strong model reading the earnings
call is the most powerful single input in this competition; how to use one
well is the subject of FINM 33200.
