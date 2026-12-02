# Fine-tune a model to write news summaries

Fine-tunes a sequence-to-sequence model, such as Flan-T5, to summarise news
articles, then generates a summary of every held-out article and scores the
summaries with ROUGE. Generating needs a GPU; scoring does not, so the two are
separate tasks.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Prepare the splits, print the mean article and summary lengths | `swaleio/duckdb` | `cpu-4` |
| Tokenize articles and summaries ([`preprocess.py`](preprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Generate a summary of each eval article, with beam search ([`generate.py`](generate.py)) | `swaleio/transformers` | `a100-1` |
| Score ROUGE-1, ROUGE-2 and ROUGE-L ([`score.py`](score.py)) | `swaleio/python-3-13` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU.

These scripts also serve the [translation](../translation) workflow.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `google/flan-t5-small` | Sequence-to-sequence model to fine-tune. |
| `train_data`, `eval_data` | the train and validation splits of `abisee/cnn_dailymail` 3.0.0 | Parquet files or globs, as DuckDB paths. |
| `source_column`, `target_column` | `article`, `highlights` | Columns holding each article and its reference summary. |
| `train_rows`, `eval_rows` | `10000`, `500` | Rows to use from each. |
| `prefix` | `summarize: ` | Text put before every article, as T5 models expect. |
| `epochs` | `1` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, each eval article's
reference and generated summary in `predictions.parquet`, and the ROUGE scores
in `metrics.json`.

## Licenses

- Model: [google/flan-t5-small](https://huggingface.co/google/flan-t5-small), Apache-2.0.
- Dataset: [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail), Apache-2.0.
- Packages the steps install: Transformers, Tokenizers, Datasets, SentencePiece and the Hugging Face Hub client to tokenize, and rouge-score (with absl-py, NLTK and NumPy) and PyArrow to score, all under permissive licenses (Apache-2.0 and BSD).
