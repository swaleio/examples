"""Counts how many words each transcript gets wrong, on a CPU.

Word error rate is the edits a transcript needs to become the reference, over
the reference's own length. This writes the edits and the length of every clip
so the run can add them up across the whole set, which is what a word error
rate is: the totals divided, not the average of the clips' own rates.
"""

import argparse
import json
import re
import unicodedata

PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)


def words_of(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return PUNCTUATION.sub(" ", text).split()


def edits(reference, transcript):
    """The fewest word insertions, deletions and replacements between the two."""
    previous = list(range(len(transcript) + 1))
    for row, word in enumerate(reference, start=1):
        current = [row]
        for column, other in enumerate(transcript, start=1):
            current.append(min(previous[column] + 1,
                               current[column - 1] + 1,
                               previous[column - 1] + (word != other)))
        previous = current
    return previous[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcripts", nargs="+", required=True, help="name=path of each transcript file")
    parser.add_argument("--output", required=True, help="JSONL file of the counts per clip")
    args = parser.parse_args()

    counted = {}
    for pair in args.transcripts:
        name, _, path = pair.partition("=")
        if not path:
            raise SystemExit(f"Give each transcript as name=path, not {pair!r}")
        with open(path) as file:
            for line in file:
                row = json.loads(line)
                reference = words_of(row["reference"])
                clip = counted.setdefault(row["clip"], {"clip": row["clip"], "words": len(reference),
                                                      "reference": row["reference"]})
                clip[f"{name}_edits"] = edits(reference, words_of(row["transcript"]))
                clip[f"{name}_transcript"] = row["transcript"]

    with open(args.output, "w") as output:
        for clip in sorted(counted.values(), key=lambda each: each["clip"]):
            output.write(json.dumps(clip) + "\n")
    print(f"{len(counted)} clips scored")


if __name__ == "__main__":
    main()
