# Fine-tune sentence embeddings for retrieval

Fine-tunes a sentence-embedding model with Sentence Transformers so that a
question lands close to the text that answers it, then checks that retrieval
got better: the base model and the fine-tuned model each embed the same
held-out questions and answers, and SQL ranks every answer for every question
and reports recall at 1 and 10 and the mean reciprocal rank for both.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Build the train and eval pairs | `swaleio/duckdb` | `cpu-4` |
| Train with multiple-negatives ranking loss ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Embed the eval pairs with the base model, and with the fine-tuned model ([`embed.py`](embed.py)) | `swaleio/transformers` | `a100-1` each |
| Rank and compare retrieval | `swaleio/duckdb` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

The base model embeds the eval pairs while the other one trains.

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU. With multiple-negatives ranking
loss each batch's other pairs are its negatives, so the batch cannot be split
either.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence-embedding model to fine-tune. |
| `train_data`, `eval_data` | the train and test splits of `openai/gsm8k` | Parquet files or globs, as DuckDB paths. |
| `anchor_column` | `question` | Column holding the query side of each pair. |
| `positive_column` | `answer` | Column holding the text that answers it. |
| `epochs` | `1` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, both models' vectors in
`vectors-base.parquet` and `vectors-tuned.parquet`, and the comparison in the
last task's log.

## Licenses

- Model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0.
- Dataset: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
- Packages the GPU steps install: Sentence Transformers (Apache-2.0), scikit-learn, SciPy, joblib, threadpoolctl and cloudpickle (BSD-3-Clause) and narwhals (MIT).
