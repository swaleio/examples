"""Trains a gradient-boosted trees model on a table, on a CPU, with scikit-learn.

Text columns become categorical features that the model splits on directly; no
encoding step is needed. Saves the fitted model with joblib and the feature
list beside it. Training is one scikit-learn fit() call, the one step of the
workflow that stays a single script.
"""

import argparse
import json

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def features(frame, target):
    frame = frame.drop(columns=[target])
    for column in frame.columns:
        if frame[column].dtype == object or str(frame[column].dtype) == "str":
            frame[column] = frame[column].astype("category")
    return frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="Parquet file of training rows")
    p.add_argument("--target", required=True, help="Column to predict")
    p.add_argument("--task", choices=["classification", "regression"], required=True)
    p.add_argument("--output", required=True, help="Directory the model is saved to")
    args = p.parse_args()

    frame = pd.read_parquet(args.train)
    x, y = features(frame, args.target), frame[args.target]
    estimator = HistGradientBoostingClassifier if args.task == "classification" else HistGradientBoostingRegressor
    model = estimator(categorical_features="from_dtype", max_iter=300, early_stopping=True, random_state=0)
    model.fit(x, y)
    joblib.dump(model, f"{args.output}/model.joblib")
    with open(f"{args.output}/features.json", "w") as f:
        json.dump({"target": args.target, "task": args.task,
                   "categories": {c: list(x[c].cat.categories) for c in x.columns if x[c].dtype.name == "category"},
                   "features": list(x.columns)}, f, indent=2)
    print(f"trained on {len(x)} rows, {x.shape[1]} features, {model.n_iter_} boosting iterations")


if __name__ == "__main__":
    main()
