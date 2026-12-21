"""Scores translations against their references with BLEU and chrF, on a CPU.

Writes the scores to a JSON file.
"""

import argparse
import json

import pyarrow.parquet as pq
import sacrebleu


def bleu(predictions, references):
    return {"bleu": round(sacrebleu.corpus_bleu(predictions, [references]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(predictions, [references]).score, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True, help="Parquet file with reference and prediction columns")
    p.add_argument("--output", required=True, help="JSON file the scores are written to")
    args = p.parse_args()

    table = pq.read_table(args.predictions).to_pydict()
    scores = {"rows": len(table["prediction"]), **bleu(table["prediction"], table["reference"])}
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
