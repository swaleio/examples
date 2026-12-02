"""Evaluates the trained model on the held-out rows, on a CPU, with scikit-learn.

Classification reports accuracy, macro F1 and, for two classes, ROC AUC;
regression reports mean absolute error, root mean squared error and R squared.
Writes the scores to a JSON file and each row's prediction to Parquet.
"""

import argparse
import json

import joblib
import pandas as pd
from sklearn import metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory holding model.joblib and features.json")
    p.add_argument("--test", required=True, help="Parquet file of held-out rows")
    p.add_argument("--output", required=True, help="JSON file the scores are written to")
    p.add_argument("--predictions", required=True, help="Parquet file the predictions are written to")
    args = p.parse_args()

    model = joblib.load(f"{args.model}/model.joblib")
    with open(f"{args.model}/features.json") as f:
        spec = json.load(f)
    frame = pd.read_parquet(args.test)
    x, y = frame[spec["features"]].copy(), frame[spec["target"]]
    for column, categories in spec["categories"].items():
        x[column] = pd.Categorical(x[column], categories=categories)
    predicted = model.predict(x)
    if spec["task"] == "classification":
        scores = {"accuracy": metrics.accuracy_score(y, predicted),
                  "macro_f1": metrics.f1_score(y, predicted, average="macro")}
        if len(model.classes_) == 2:
            scores["roc_auc"] = metrics.roc_auc_score(y, model.predict_proba(x)[:, 1])
    else:
        scores = {"mean_absolute_error": metrics.mean_absolute_error(y, predicted),
                  "root_mean_squared_error": metrics.root_mean_squared_error(y, predicted),
                  "r2": metrics.r2_score(y, predicted)}
    scores = {"rows": len(y), **{k: round(float(v), 4) for k, v in scores.items()}}
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    pd.DataFrame({"actual": y, "predicted": predicted}).to_parquet(args.predictions)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
