"""Redacts one shard of documents and checks what the redaction missed, on a CPU.

Presidio finds the personal details in a document and replaces each with a
label saying what kind it was, so the document still reads. Because every
document in the set comes with the values it holds, the script can then look
for each of those values in the redacted text: anything still there is a leak,
and that is what the run reports.
"""

import argparse
import ast
import json

from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig


def leaks(values, redacted):
    lowered = redacted.casefold()
    return [value for value in values if value.casefold() in lowered]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--documents", required=True, help="JSONL file of the documents")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--score-threshold", type=float, default=0.4)
    parser.add_argument("--redacted", required=True, help="JSONL file the redacted documents go to")
    parser.add_argument("--output", required=True, help="JSONL file the check goes to")
    args = parser.parse_args()

    with open(args.documents) as file:
        documents = [json.loads(line) for line in file]
    mine = [row for index, row in enumerate(documents) if index % args.shards == args.shard]
    print(f"Shard {args.shard}: {len(mine)} of {len(documents)} documents", flush=True)

    analyzer = AnalyzerEngine()
    anonymizer = AnonymizerEngine()
    # Each detail is replaced by the kind of detail it was, so the text still reads.
    label = {"DEFAULT": OperatorConfig("replace", {"new_value": "<REDACTED>"})}

    with open(args.redacted, "w") as redacted_file, open(args.output, "w") as output:
        for row in mine:
            found = analyzer.analyze(text=row["text"], language=args.language,
                                     score_threshold=args.score_threshold)
            for result in found:
                label[result.entity_type] = OperatorConfig("replace", {"new_value": f"<{result.entity_type}>"})
            redacted = anonymizer.anonymize(text=row["text"], analyzer_results=found, operators=label).text

            # The set lists each document's details as a Python literal, not as JSON.
            listed = ast.literal_eval(row["entities"]) if isinstance(row["entities"], str) else row["entities"]
            values = [entry["entity"] for entry in listed]
            missed = leaks(values, redacted)
            redacted_file.write(json.dumps({"uid": row["uid"], "redacted": redacted}) + "\n")
            for entry in listed:
                output.write(json.dumps({
                    "uid": row["uid"],
                    "value": entry["entity"],
                    "kind": (entry.get("types") or ["unknown"])[0],
                    "leaked": entry["entity"] in missed,
                    "found_by_presidio": len(found),
                }) + "\n")
            if missed:
                print(f"{row['uid']}: {len(missed)} of {len(values)} still there", flush=True)

    print(f"Shard {args.shard}: done", flush=True)


if __name__ == "__main__":
    main()
