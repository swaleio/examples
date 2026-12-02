# Fine-tune an encoder for text regression

Fine-tunes an encoder model to predict a number for each text. The default data
is FineWeb-Edu's set of web pages scored from 0 to 5 for educational value, the
kind of scorer used to filter pre-training data. Only training and prediction
hold a GPU.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Prepare the train and eval splits, print each one's mean and spread | `swaleio/duckdb` | `cpu-4` |
| Tokenize both splits ([`preprocess.py`](../text-classification/preprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train with one output and a mean-squared-error loss ([`train.py`](../text-classification/train.py) `--regression`) | `swaleio/transformers` | `a100-1` |
| Predict the eval split ([`predict.py`](../text-classification/predict.py)) | `swaleio/transformers` | `a100-1` |
| Compute mean squared error, mean absolute error, Pearson correlation and rounded accuracy | `swaleio/duckdb` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

The scripts are the [text classification](../text-classification) workflow's,
run with `--regression`.

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `answerdotai/ModernBERT-base` | Encoder model to fine-tune. |
| `train_data`, `eval_data` | two shards of `HuggingFaceFW/fineweb-edu-llama3-annotations` | Parquet files or globs, as DuckDB paths. |
| `text_column` | `text` | Column holding the text. |
| `target_column` | `score` | Column holding the number to predict. |
| `train_rows`, `eval_rows` | `20000`, `2000` | Rows to use from each. |
| `epochs` | `2` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, the predictions in
`predictions.parquet`, and the error measures in `metrics.json`.

## Licenses

- Model: [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), Apache-2.0.
- Dataset: [HuggingFaceFW/fineweb-edu-llama3-annotations](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations), ODC-By 1.0; its texts come from FineWeb, also ODC-By, and Common Crawl's terms of use apply.
- Packages the tokenize step installs: Transformers, Tokenizers, Datasets, SentencePiece and the Hugging Face Hub client, Apache-2.0.
