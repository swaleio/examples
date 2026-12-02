# Embed a dataset

Computes a vector for every row of a dataset with an embedding model, for
search, clustering or deduplication. Text Embeddings Inference serves the
model on a GPU, and several small client tasks, one per shard, send it the
rows at the same time; a last step gathers the vectors into one Parquet file.
When the clients are done, the platform stops the server.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Number the rows and split them into shards | `swaleio/duckdb` | `cpu-4` |
| Serve the embedding model, as a runner | `swaleio/tei-serve` | `a100-1` |
| Wait for the server, checking every 5 seconds | `swaleio/http-request` | `cpu-4` |
| For each shard: embed its rows, 32 per request | `swaleio/python-3-13` | `cpu-4` |
| Gather the vectors into `embeddings.parquet` | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. Each client is a short Python script that uses only
the standard library.

`swaleio/vllm-batch` can also embed, through `/v1/embeddings` requests, when
vLLM supports the model; Text Embeddings Inference serves more embedding and
reranker architectures and is built for this one job.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `BAAI/bge-small-en-v1.5` | Embedding model on the Hugging Face Hub. |
| `dataset` | the train split of `openai/gsm8k` | Parquet file or glob, as a DuckDB path. |
| `text_column` | `question` | Column to embed. |
| `shards` | `["0", "1", "2", "3"]` | One client task per element. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the embeddings to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

`embeddings.parquet` on the workspace, with `id`, `text` and `embedding` (a
`FLOAT[]`) for every row.

## Licenses of the defaults

- Model: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT.
- Dataset: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
