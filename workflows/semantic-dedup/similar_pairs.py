"""Finds pairs of rows whose embeddings are nearly the same, on a CPU, with NumPy.

Compares every row with every other in blocks, so memory stays bounded, and
writes each pair above --threshold cosine similarity. Then keeps the first row
of each group of near-duplicates and lists the others to drop. This is the
step of the workflow that stays a single script: the all-pairs comparison is
one matrix product per block.
"""

import argparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", required=True, help="Parquet file with id and embedding columns")
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--pairs", required=True, help="Parquet file the similar pairs are written to")
    p.add_argument("--drop", required=True, help="Parquet file the ids to drop are written to")
    p.add_argument("--block", type=int, default=2048)
    args = p.parse_args()

    table = pq.read_table(args.embeddings)
    ids = np.array(table.column("id").to_pylist())
    vectors = np.array(table.column("embedding").to_pylist(), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    left, right, scores = [], [], []
    for start in range(0, len(vectors), args.block):
        similarity = vectors[start:start + args.block] @ vectors.T
        rows, columns = np.nonzero(similarity >= args.threshold)
        keep = columns > rows + start
        left += ids[rows[keep] + start].tolist()
        right += ids[columns[keep]].tolist()
        scores += similarity[rows[keep], columns[keep]].round(4).tolist()
    pq.write_table(pa.table({"left_id": left, "right_id": right, "similarity": scores}), args.pairs)

    # Union-find over the pairs: every group keeps its smallest id.
    parent = {}

    def root(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    for a, b in zip(left, right):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    drop = sorted(x for x in set(left) | set(right) if root(x) != x)
    pq.write_table(pa.table({"id": drop}), args.drop)
    print(f"{len(ids)} rows, {len(left)} similar pairs, {len(drop)} rows to drop")


if __name__ == "__main__":
    main()
