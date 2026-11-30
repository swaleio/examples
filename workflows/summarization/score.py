"""Scores generated texts against their references, on a CPU.

Used by the summarization workflow (ROUGE, with rouge-score) and the
translation workflow (BLEU and chrF, with sacrebleu). Writes the scores to a
JSON file.
"""

import argparse
import json

import pyarrow.parquet as pq


def rouge(predictions, references):
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for prediction, reference in zip(predictions, references):
        for name, score in scorer.score(reference, prediction).items():
            totals[name] += score.fmeasure
    return {name: round(100 * total / len(predictions), 2) for name, total in totals.items()}


def bleu(predictions, references):
    import sacrebleu

    return {"bleu": round(sacrebleu.corpus_bleu(predictions, [references]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(predictions, [references]).score, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True, help="Parquet file with reference and prediction columns")
    p.add_argument("--metric", choices=["rouge", "bleu"], required=True)
    p.add_argument("--output", required=True, help="JSON file the scores are written to")
    args = p.parse_args()

    table = pq.read_table(args.predictions).to_pydict()
    measure = rouge if args.metric == "rouge" else bleu
    scores = {"rows": len(table["prediction"]), **measure(table["prediction"], table["reference"])}
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
