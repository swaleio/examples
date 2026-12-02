"""Picks each question's answer from the window scores, on a CPU, with the standard library only.

For every window, the best-scoring start and end tokens inside the context, at
most --max-answer-tokens apart, give a candidate span; the best candidate over
all of a question's windows is the answer, cut out of the context by character
offsets.
"""

import argparse
import json
from collections import defaultdict


def best_spans(start, end, offsets, n_best, max_tokens):
    starts = sorted(range(len(start)), key=start.__getitem__, reverse=True)[:n_best]
    ends = sorted(range(len(end)), key=end.__getitem__, reverse=True)[:n_best]
    for s in starts:
        for e in ends:
            if offsets[s] is None or offsets[e] is None or e < s or e - s + 1 > max_tokens:
                continue
            yield start[s] + end[e], offsets[s][0], offsets[e][1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True, help="JSON Lines file of window scores from predict.py")
    p.add_argument("--examples", required=True, help="JSON Lines file of the eval questions with id and context")
    p.add_argument("--output", required=True, help="JSON Lines file the answers are written to")
    p.add_argument("--n-best", type=int, default=20)
    p.add_argument("--max-answer-tokens", type=int, default=60)
    args = p.parse_args()

    best = defaultdict(lambda: (float("-inf"), 0, 0))
    with open(args.scores) as f:
        for line in f:
            window = json.loads(line)
            for candidate in best_spans(window["start"], window["end"], window["offsets"],
                                        args.n_best, args.max_answer_tokens):
                if candidate[0] > best[window["example_id"]][0]:
                    best[window["example_id"]] = candidate
    count = 0
    with open(args.examples) as f, open(args.output, "w") as out:
        for line in f:
            example = json.loads(line)
            _, start, end = best[example["id"]]
            out.write(json.dumps({"id": example["id"], "prediction": example["context"][start:end],
                                  "answers": example["answers"]}) + "\n")
            count += 1
    print(f"answered {count} questions")


if __name__ == "__main__":
    main()
