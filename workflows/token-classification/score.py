"""Scores predicted entity spans against the gold spans, on a CPU, with the standard library only.

An entity counts as found only when its type and its exact word span match a
gold entity (IOB2 tags: B- starts an entity, I- continues it). Prints precision,
recall and F1 overall and per entity type, and writes them to a JSON file.
"""

import argparse
import json
from collections import Counter


def spans(tags):
    """Returns the (type, start, end) of every entity in a sequence of IOB2 tags."""
    found, start, kind = [], None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        prefix, _, entity = tag.partition("-")
        if start is not None and (prefix != "I" or entity != kind):
            found.append((kind, start, i))
            start = kind = None
        if prefix == "B" or (prefix == "I" and start is None):
            start, kind = i, entity
    return found


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True, help="JSON Lines file with gold and predicted tags per sentence")
    p.add_argument("--output", required=True, help="JSON file the scores are written to")
    args = p.parse_args()

    tp, fp, fn = Counter(), Counter(), Counter()
    with open(args.predictions) as f:
        for line in f:
            row = json.loads(line)
            gold, predicted = set(spans(row["gold"])), set(spans(row["predicted"]))
            for kind, *_ in gold & predicted:
                tp[kind] += 1
            for kind, *_ in predicted - gold:
                fp[kind] += 1
            for kind, *_ in gold - predicted:
                fn[kind] += 1

    scores = {"overall": dict(zip(("precision", "recall", "f1"), prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))))}
    for kind in sorted(set(tp) | set(fn), key=lambda k: -(tp[k] + fn[k])):
        scores[kind] = dict(zip(("precision", "recall", "f1"), prf(tp[kind], fp[kind], fn[kind])), entities=tp[kind] + fn[kind])
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    for kind, score in scores.items():
        print(f"{kind:32} {score}")


if __name__ == "__main__":
    main()
