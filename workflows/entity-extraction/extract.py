"""Extracts named entities of chosen types from one shard of texts with GLiNER, on a CPU.

GLiNER takes the entity types as plain words at run time, so no training is
needed. Writes one JSON line per entity found. Extraction over the shard is the
step that stays a single script: one model pass per text.
"""

import argparse
import json

import pyarrow.parquet as pq
from gliner import GLiNER


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory or Hugging Face repo id of the GLiNER model")
    p.add_argument("--texts", required=True, help="Parquet file with id and text columns")
    p.add_argument("--shard", type=int, required=True, help="This task's shard number")
    p.add_argument("--shards", type=int, required=True, help="How many shards there are")
    p.add_argument("--labels", required=True, help="Entity types, separated by commas")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--output", required=True, help="JSON Lines file the entities are written to")
    args = p.parse_args()

    model = GLiNER.from_pretrained(args.model)
    labels = [label.strip() for label in args.labels.split(",")]
    rows = [r for r in pq.read_table(args.texts).to_pylist() if r["id"] % args.shards == args.shard]
    found = 0
    with open(args.output, "w") as out:
        for row in rows:
            for entity in model.predict_entities(row["text"], labels, threshold=args.threshold):
                out.write(json.dumps({"id": row["id"], "text": entity["text"], "label": entity["label"],
                                      "score": round(entity["score"], 4), "start": entity["start"],
                                      "end": entity["end"]}) + "\n")
                found += 1
    print(f"shard {args.shard}: {len(rows)} texts, {found} entities")


if __name__ == "__main__":
    main()
