"""Compares this run's candidates with the model saved from earlier runs, on a CPU.

Scores the saved model on the same held-out rows as the candidates, rather than
trusting the score it was saved with, so a change in the data cannot flatter it.
Writes the winner to its own directory and exports whether to replace the saved
model, which the workflow reads to decide whether to push.
"""

import argparse
import glob
import json
import os
import shutil

import joblib
import pandas as pd
from sklearn import metrics


def score_saved(directory, test, metric):
    model = joblib.load(f"{directory}/model.joblib")
    with open(f"{directory}/features.json") as file:
        spec = json.load(file)
    frame = pd.read_parquet(test)
    rows, actual = frame[spec["features"]].copy(), frame[spec["target"]]
    for column, values in spec["categories"].items():
        rows[column] = pd.Categorical(rows[column], categories=values)
    predicted = model.predict(rows)
    if metric == "accuracy":
        return float(metrics.accuracy_score(actual, predicted))
    if metric == "macro_f1":
        return float(metrics.f1_score(actual, predicted, average="macro"))
    if metric == "roc_auc" and len(model.classes_) == 2:
        return float(metrics.roc_auc_score(actual, model.predict_proba(rows)[:, 1]))
    raise SystemExit(f"The saved model cannot be scored on {metric}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, help="Directory holding one subdirectory per candidate")
    parser.add_argument("--saved", required=True, help="Directory the saved model was pulled into, empty on a first run")
    parser.add_argument("--test", required=True, help="Parquet file of held-out rows")
    parser.add_argument("--metric", required=True, help="Metric that decides, as named in a candidate's metrics.json")
    parser.add_argument("--margin", type=float, required=True, help="How much better a candidate must be to replace the saved model")
    parser.add_argument("--output", required=True, help="Directory the winner is written to")
    args = parser.parse_args()

    candidates = []
    for metrics_file in sorted(glob.glob(f"{args.candidates}/*/metrics.json")):
        with open(metrics_file) as file:
            scores = json.load(file)
        if args.metric not in scores:
            raise SystemExit(f"{metrics_file} has no {args.metric}; it holds {', '.join(sorted(scores))}")
        candidates.append({"directory": os.path.dirname(metrics_file), **scores})
    if not candidates:
        raise SystemExit(f"No candidate was trained in {args.candidates}")

    best = max(candidates, key=lambda candidate: candidate[args.metric])
    saved = f"{args.saved}/model.joblib"
    previous = score_saved(args.saved, args.test, args.metric) if os.path.isfile(saved) else None

    print(f"{'learning rate':>14}  {args.metric}")
    for candidate in sorted(candidates, key=lambda candidate: candidate[args.metric], reverse=True):
        mark = " <- best of this run" if candidate is best else ""
        print(f"{candidate['learning_rate']:>14}  {candidate[args.metric]:.4f}{mark}")
    if previous is None:
        print("Nothing was saved yet, so this run's best model is saved as the first.")
    else:
        print(f"{'saved':>14}  {previous:.4f}  (needs {args.margin} more to be replaced)")

    replace = previous is None or best[args.metric] > previous + args.margin
    if replace:
        shutil.rmtree(args.output, ignore_errors=True)
        shutil.copytree(best["directory"], args.output)
        print(f"Replacing the saved model with the candidate at learning rate {best['learning_rate']}.")
    else:
        print("Keeping the saved model: no candidate beat it by the margin.")

    with open(os.environ["WORKFLOW_ENV"], "a") as exports:
        exports.write(f"REPLACE={'true' if replace else 'false'}\n")
        exports.write(f"WINNER_LEARNING_RATE={best['learning_rate']}\n")
        exports.write(f"WINNER_SCORE={best[args.metric]:.4f}\n")
        exports.write(f"SAVED_SCORE={'none' if previous is None else format(previous, '.4f')}\n")


if __name__ == "__main__":
    main()
