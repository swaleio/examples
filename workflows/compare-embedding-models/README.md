# Compare embedding models on a labeled retrieval set

Measures which embedding model finds the right documents. Every candidate is
served on its own GPU at the same time, embeds the same documents and the same
queries, and searches with cosine similarity; the results are then scored
against the labels the set ships with, so the comparison rests on answers
someone checked rather than on a judge's opinion.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Keep the labeled queries, write the documents and queries out | `swaleio/duckdb` | `cpu-4` |
| For each model: serve it, as a runner | `swaleio/tei-serve` | `a100-1` each |
| For each model: wait for the server, checking every 5 seconds | `swaleio/http-request` | `cpu-4` each |
| For each model: embed the documents, and the queries ([`embed.py`](embed.py)) | `swaleio/python-3-13` | `cpu-4` each |
| For each model: search, and score the results | `swaleio/duckdb` | `cpu-4` each |
| Rank the models | `swaleio/duckdb` | `cpu-4` |

Each model's server stops as soon as that model's two embedding tasks finish,
so no GPU is held while the scoring runs. The embedding client is a short
Python script that uses only the standard library.

**The two scores.** nDCG@k rewards a model for putting labeled documents near
the top, counting a document at rank 1 more than the same document at rank 10,
and 1.0 means every labeled document came first. Recall@k is the share of a
query's labeled documents that appear at all in its top k. Both are averaged
over the queries.

**Texts are embedded as they are.** Some models expect a short instruction in
front of a query, and score poorly without it; the defaults here do not, so
they can be compared as they come. Check a model's card before adding it.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `models` | `["BAAI/bge-small-en-v1.5", "thenlper/gte-small"]` | One GPU task serves each. |
| `corpus` | the documents of `BeIR/scifact` | Parquet file or glob, as a DuckDB path, with `_id`, `title` and `text`. |
| `queries` | the queries of `BeIR/scifact` | Parquet file or glob, as a DuckDB path, with `_id` and `text`. |
| `labels` | the test labels of `BeIR/scifact-qrels` | Parquet file or glob with `query-id`, `corpus-id` and `score`. |
| `top_k` | `10` | Number of results each score looks at. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |

Serving a gated model reads the secret `hf_token`.

## Output

`ranking.parquet` on the workspace, one row per model with its nDCG and recall,
best first, and the same table in the last task's log. Each model's vectors stay
in `embeddings/`.

## Licenses of the defaults

- Models: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and [thenlper/gte-small](https://huggingface.co/thenlper/gte-small), MIT.
- Retrieval set: [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) and [BeIR/scifact-qrels](https://huggingface.co/datasets/BeIR/scifact-qrels), CC BY-SA 4.0.
