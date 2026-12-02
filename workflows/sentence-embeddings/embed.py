"""Embeds the eval queries and their corpus with a sentence-embedding model, on a GPU.

Writes one Parquet file per model with each text's role, id and vector, so the
retrieval metrics can be computed in SQL without a GPU.
"""

import argparse

import pyarrow as pa
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory of the model")
    p.add_argument("--pairs", required=True, help="Parquet file with id, anchor and positive columns")
    p.add_argument("--output", required=True, help="Parquet file the vectors are written to")
    args = p.parse_args()

    model = SentenceTransformer(args.model, device="cuda")
    pairs = pq.read_table(args.pairs).to_pydict()
    queries = model.encode(pairs["anchor"], batch_size=128, normalize_embeddings=True).tolist()
    corpus = model.encode(pairs["positive"], batch_size=128, normalize_embeddings=True).tolist()
    count = len(pairs["id"])
    pq.write_table(pa.table({
        "role": ["query"] * count + ["document"] * count,
        "id": pairs["id"] * 2,
        "embedding": queries + corpus,
    }), args.output)
    print(f"embedded {count} queries and {count} documents")


if __name__ == "__main__":
    main()
