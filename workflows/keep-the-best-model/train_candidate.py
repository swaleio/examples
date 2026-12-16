"""Trains one candidate model on a table and scores it on the held-out rows, on a CPU.

Each candidate differs only in its learning rate, so the run compares settings
on the same rows. Training is one scikit-learn fit() call, the one step that
stays a single script.
"""

import argparse
import json
import os

import joblib
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import HistGradientBoostingClassifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="Parquet file of training rows")
    parser.add_argument("--test", required=True, help="Parquet file of held-out rows")
    parser.add_argument("--target", required=True, help="Column to predict")
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--output", required=True, help="Directory the candidate is written to")
    args = parser.parse_args()

    frame = pd.read_parquet(args.train)
    features = frame.drop(columns=[args.target])
    for column in features.columns:
        if features[column].dtype == object or str(features[column].dtype) == "str":
            features[column] = features[column].astype("category")

    model = HistGradientBoostingClassifier(categorical_features="from_dtype",
                                           learning_rate=args.learning_rate,
                                           max_iter=args.max_iterations,
                                           early_stopping=True, random_state=0)
    model.fit(features, frame[args.target])

    categories = {c: list(features[c].cat.categories) for c in features.columns
                  if features[c].dtype.name == "category"}
    held_out = pd.read_parquet(args.test)
    rows = held_out[list(features.columns)].copy()
    for column, values in categories.items():
        rows[column] = pd.Categorical(rows[column], categories=values)
    actual, predicted = held_out[args.target], model.predict(rows)
    scores = {"rows": len(actual),
              "accuracy": round(float(metrics.accuracy_score(actual, predicted)), 4),
              "macro_f1": round(float(metrics.f1_score(actual, predicted, average="macro")), 4)}
    if len(model.classes_) == 2:
        scores["roc_auc"] = round(float(metrics.roc_auc_score(actual, model.predict_proba(rows)[:, 1])), 4)

    os.makedirs(args.output, exist_ok=True)
    joblib.dump(model, f"{args.output}/model.joblib")
    with open(f"{args.output}/features.json", "w") as file:
        json.dump({"target": args.target, "task": "classification",
                   "categories": categories, "features": list(features.columns)}, file, indent=2)
    with open(f"{args.output}/metrics.json", "w") as file:
        json.dump({"learning_rate": args.learning_rate, "boosting_iterations": int(model.n_iter_),
                   **scores}, file, indent=2)
    print(f"learning rate {args.learning_rate}: {json.dumps(scores)}")


if __name__ == "__main__":
    main()
