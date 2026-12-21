"""Scores generated summaries against their references with ROUGE, on a CPU.

Writes the scores to a JSON file.
"""

import argparse
import json

import pyarrow.parquet as pq
from rouge_score import rouge_scorer


def rouge(predictions, references):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for prediction, reference in zip(predictions, references):
        for name, score in scorer.score(reference, prediction).items():
            totals[name] += score.fmeasure
    return {name: round(100 * total / len(predictions), 2) for name, total in totals.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True, help="Parquet file with reference and prediction columns")
    p.add_argument("--output", required=True, help="JSON file the scores are written to")
    args = p.parse_args()

    table = pq.read_table(args.predictions).to_pydict()
    scores = {"rows": len(table["prediction"]), **rouge(table["prediction"], table["reference"])}
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
