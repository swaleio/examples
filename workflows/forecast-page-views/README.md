# Forecast page views and score the forecast

Forecasts how often Wikipedia articles will be read, and checks the forecast
against a rule anyone could apply by hand. The run takes a month's most-read
articles, fetches each one's daily views, holds back the last few weeks, and
lets both a time-series model and the plain rule predict them. Only then does
it forecast the days that have not happened yet.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Install the packages once, onto the workspace | `swaleio/python-3-13` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Pick the month's most-read articles | `swaleio/python-3-13` | `cpu-4` |
| For each shard: fetch, forecast and score its articles ([`forecast.py`](forecast.py)) | `swaleio/python-3-13` | `cpu-4` each |
| Summarize the scores, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** a shard's forecasting, which fetches its articles,
hands them to the model in one call, and scores what comes back.

**The rule it is measured against** repeats the last week: every forecast day
takes the views of the same weekday before it. Page views have a strong weekly
shape, so that rule is harder to beat than it sounds, and a model that cannot
beat it is not earning its place. The summary gives how often the model wins,
the median error of each, and the articles where the gap is widest either way.

**Why the scores mean something:** the held-back days are recent, well after
the model was trained, and neither the model nor the rule sees them. The model
is given every article of a shard in one call, which is how it learns from
related series.

**Installed once:** the install step puts the packages in `packages/` on the
workspace, which every task of the run mounts, and each shard imports them from
there. Adding shards adds no installs.

The whole job runs on CPUs.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `amazon/chronos-2` | Time-series model on the Hugging Face Hub. |
| `project` | `en.wikipedia` | Wikimedia project the views come from. |
| `month` | `2026/11` | Month whose most-read articles are taken, as `YYYY/MM`. |
| `articles` | `50` | How many of them to forecast. |
| `history_days` | `400` | Days of history per article. |
| `horizon` | `28` | Days held back, and days forecast. |
| `season` | `7` | Season the plain rule repeats, in days. |
| `shards` | `["0", "1", "2", "3"]` | One forecasting task per element. |
| `user_agent` | this repository's name and address | What the fetches call themselves; Wikimedia asks scripts to say who they are. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the scores to, as `data/train.parquet`. |

The download and the upload read the secret `hf_token`.

## Output

`forecasts.parquet` on the workspace: one row per article with its mean views,
the model's error, the rule's error, which of them won, and the next `horizon`
days as a list. The summary is in the last task's log.

## Licenses of the defaults

- Model: [amazon/chronos-2](https://huggingface.co/amazon/chronos-2), Apache-2.0.
- Views: the [Wikimedia pageviews API](https://wikimedia.org/api/rest_v1/), CC0.
- Packages the install step installs: PyTorch, pandas and chronos-forecasting (Apache-2.0 and BSD-3-Clause), with NumPy (BSD-3-Clause) and PyArrow (Apache-2.0).
