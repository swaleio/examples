"""Sends every line of a JSONL file to a Text Embeddings Inference server, on a CPU.

The file holds one `{"id": ..., "text": ...}` per line, and the server returns a
vector per text. Only the standard library is used, so the task needs no
install step.
"""

import argparse
import json
import os
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--texts", required=True, help="JSONL file of id and text")
    parser.add_argument("--server", required=True, help="Address of the embedding server")
    parser.add_argument("--batch", type=int, default=32, help="Texts per request")
    parser.add_argument("--output", required=True, help="JSONL file of id and embedding")
    args = parser.parse_args()

    with open(args.texts) as file:
        rows = [json.loads(line) for line in file if line.strip()]

    def embed(texts):
        body = json.dumps({"inputs": texts, "truncate": True}).encode()
        request = urllib.request.Request(args.server, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as output:
        for start in range(0, len(rows), args.batch):
            batch = rows[start:start + args.batch]
            for row, vector in zip(batch, embed([row["text"] for row in batch])):
                output.write(json.dumps({"id": row["id"], "embedding": vector}) + "\n")
    print(f"embedded {len(rows)} texts from {os.path.basename(args.texts)}")


if __name__ == "__main__":
    main()
