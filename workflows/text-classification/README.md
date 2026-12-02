# Fine-tune an encoder for text classification

Fine-tunes an encoder model, such as ModernBERT, to put texts into classes, and
measures it on held-out rows. The work is split so that only training and
prediction hold a GPU: the splits are prepared with SQL, tokenizing runs on a
CPU, and the scores are computed with SQL.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Prepare the train and eval splits, count each label | `swaleio/duckdb` | `cpu-4` |
| Tokenize both splits ([`preprocess.py`](preprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Predict the eval split ([`predict.py`](predict.py)) | `swaleio/transformers` | `a100-1` |
| Compute accuracy, per-class F1 and macro F1 | `swaleio/duckdb` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the training loop, in `train.py`. The model, the
optimizer and the batches live together on one GPU for the whole of training,
so it cannot be cut into tasks.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `answerdotai/ModernBERT-base` | Encoder model to fine-tune. |
| `train_data`, `eval_data` | the train and validation splits of `google-research-datasets/poem_sentiment` | Parquet files or globs, as DuckDB paths. |
| `text_column` | `verse_text` | Column holding the text. |
| `label_column` | `label` | Column holding the label, as a number from 0. |
| `labels` | `negative,positive,no_impact,mixed` | Label names in label-number order. |
| `epochs` | `5` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, the predictions in
`predictions.parquet`, and `metrics.json` with the accuracy and macro F1.

## Licenses

- Model: [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), Apache-2.0.
- Dataset: [google-research-datasets/poem_sentiment](https://huggingface.co/datasets/google-research-datasets/poem_sentiment), CC BY 4.0.
- Packages the tokenize step installs: Transformers, Tokenizers, Datasets, SentencePiece and the Hugging Face Hub client, Apache-2.0.
