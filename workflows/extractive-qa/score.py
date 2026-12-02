"""Scores predicted answers with exact match and token F1, on a CPU, with the standard library only.

Both compare normalized text: lower case, without punctuation, articles or
extra spaces. A question with several reference answers takes the best score
over them.
"""

import argparse
import json
import re
import string
from collections import Counter


def normalize(text):
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1(prediction, reference):
    predicted, gold = normalize(prediction).split(), normalize(reference).split()
    common = sum((Counter(predicted) & Counter(gold)).values())
    if not predicted or not gold:
        return float(predicted == gold)
    if common == 0:
        return 0.0
    precision, recall = common / len(predicted), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--answers", required=True, help="JSON Lines file with prediction and answers per question")
    p.add_argument("--output", required=True, help="JSON file the scores are written to")
    args = p.parse_args()

    exact, overlap, count = 0.0, 0.0, 0
    with open(args.answers) as f:
        for line in f:
            row = json.loads(line)
            references = row["answers"]["text"]
            exact += max(float(normalize(row["prediction"]) == normalize(r)) for r in references)
            overlap += max(f1(row["prediction"], r) for r in references)
            count += 1
    scores = {"questions": count, "exact_match": round(100 * exact / count, 2), "f1": round(100 * overlap / count, 2)}
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
