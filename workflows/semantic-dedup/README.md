# Remove semantic duplicates from a dataset

Removes rows that say nearly the same thing in different words, which exact
deduplication misses. vLLM embeds every row, a short NumPy script compares
every row with every other and groups the pairs above a similarity threshold,
and DuckDB keeps one row of each group and shows the closest pairs it judged
different, so the threshold can be checked.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the embedding model | `swaleio/hf-download` | `cpu-4` |
| Number the rows, write one embedding request per row, cutting a text longer than the model takes, count exact duplicates | `swaleio/duckdb` | `cpu-4` |
| Embed | `swaleio/vllm-batch` | `a100-1` |
| Collect the vectors and count failed requests; a row whose request failed is kept | `swaleio/duckdb` | `cpu-4` |
| Find near-duplicate pairs and the rows to drop ([`similar_pairs.py`](similar_pairs.py)) | `swaleio/python-3-13` | `cpu-4` |
| Show sample pairs, write the dataset without the dropped rows | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the similarity step. Comparing every row with every
other is one matrix product per block of rows, and grouping the pairs needs all
of them at once.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `BAAI/bge-small-en-v1.5` | Embedding model vLLM serves. |
| `dataset` | the `train_prefs` split of `HuggingFaceH4/ultrafeedback_binarized` | Parquet file or glob, as a DuckDB path. |
| `text_column` | `prompt` | Column compared. |
| `limit` | `20000` | Rows to deduplicate. |
| `threshold` | `0.95` | Cosine similarity from which two rows are near-duplicates. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the result to, as `data/train.parquet`. |

The download and the upload read the secret `hf_token`.

## Output

`deduplicated.parquet` on the workspace, the similar pairs in `pairs.parquet`
and the dropped row ids in `drop.parquet`.

## Licenses

- Model: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT.
- Dataset: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized), MIT.
- Packages the similarity step installs: NumPy (BSD-3-Clause) and PyArrow (Apache-2.0).
