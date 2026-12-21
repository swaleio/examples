"""Forecasts one shard of articles and scores the forecast against a plain rule, on a CPU.

Each article's daily views are fetched, the last `horizon` days are held back,
and both the model and a seasonal rule predict them, so the two are scored on
days neither has seen. The model then forecasts the days after the end of the
history. The shard's articles go to the model in one call, which is how it
learns across related series.
"""

import argparse
import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta

import pandas as pd
from chronos import Chronos2Pipeline

VIEWS = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
         "/{project}/all-access/user/{article}/daily/{start}/{end}")


def history(article, project, start, end, agent):
    url = VIEWS.format(project=project, article=urllib.parse.quote(article, safe=""),
                       start=start.strftime("%Y%m%d"), end=end.strftime("%Y%m%d"))
    request = urllib.request.Request(url, headers={"User-Agent": agent, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            items = json.load(response)["items"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return pd.DataFrame(columns=["timestamp", "target"])
        raise
    if not items:
        return pd.DataFrame(columns=["timestamp", "target"])
    views = pd.Series({datetime.strptime(item["timestamp"], "%Y%m%d%H"): float(item["views"]) for item in items})
    # Days nobody read the article are left out of the response, so they go back in as zero views.
    views = views.reindex(pd.date_range(views.index.min(), end, freq="D"), fill_value=0.0)
    return pd.DataFrame({"timestamp": views.index, "target": views.to_numpy()})


def seasonal_forecast(values, horizon, period):
    """Repeats the last `period` days: every day is predicted by the same weekday before it."""
    season = values[-period:]
    return [season[step % period] for step in range(horizon)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--articles", required=True, help="JSONL file of articles")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--project", required=True, help="Wikimedia project, such as en.wikipedia")
    parser.add_argument("--days", type=int, required=True, help="Days of history to fetch")
    parser.add_argument("--horizon", type=int, required=True, help="Days held back, and days forecast")
    parser.add_argument("--period", type=int, default=7, help="Season the plain rule repeats")
    parser.add_argument("--agent", required=True, help="User-Agent the fetches identify themselves with")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.articles) as file:
        articles = [json.loads(line)["article"] for line in file]
    mine = [article for index, article in enumerate(articles) if index % args.shards == args.shard]

    end = date.today() - timedelta(days=2)
    start = end - timedelta(days=args.days)
    frames, kept = [], []
    for article in mine:
        series = history(article, args.project, start, end, args.agent)
        if len(series) < args.horizon * 3:
            print(f"{article}: only {len(series)} days, skipped", flush=True)
            continue
        series["id"] = article
        frames.append(series)
        kept.append(article)
    if not frames:
        raise SystemExit(f"Shard {args.shard} fetched no usable series")
    observed = pd.concat(frames, ignore_index=True).sort_values(["id", "timestamp"]).reset_index(drop=True)
    print(f"Shard {args.shard}: {len(kept)} of {len(mine)} articles, {len(observed)} days in all", flush=True)

    held_out = observed.groupby("id").tail(args.horizon)
    known = observed.drop(held_out.index)

    pipeline = Chronos2Pipeline.from_pretrained(args.model, device_map="cpu")
    backtest = pipeline.predict_df(known, prediction_length=args.horizon, quantile_levels=[0.5], freq="D",
                                   id_column="id", timestamp_column="timestamp", target="target")
    future = pipeline.predict_df(observed, prediction_length=args.horizon, quantile_levels=[0.5], freq="D",
                                 id_column="id", timestamp_column="timestamp", target="target")

    with open(args.output, "w") as output:
        for article in kept:
            actual = held_out[held_out["id"] == article]["target"].tolist()
            predicted = backtest[backtest["id"] == article]["0.5"].tolist()
            earlier = known[known["id"] == article]["target"].tolist()
            plain = seasonal_forecast(earlier, args.horizon, args.period)
            model_error = sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)
            plain_error = sum(abs(a - p) for a, p in zip(actual, plain)) / len(actual)
            ahead = future[future["id"] == article]
            output.write(json.dumps({
                "article": article,
                "days": len(earlier) + len(actual),
                "mean_views": round(sum(actual) / len(actual), 1),
                "model_error": round(model_error, 2),
                "plain_error": round(plain_error, 2),
                "model_wins": bool(model_error < plain_error),
                "forecast_from": ahead["timestamp"].min().strftime("%Y-%m-%d"),
                "forecast": [round(value, 1) for value in ahead["0.5"].tolist()],
            }) + "\n")
    print(f"Shard {args.shard}: wrote {len(kept)} rows", flush=True)


if __name__ == "__main__":
    main()
