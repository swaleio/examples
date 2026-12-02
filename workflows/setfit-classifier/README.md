# Train a few-shot classifier with SetFit

Trains a text classifier from a few labelled examples per class with SetFit:
it fine-tunes a sentence-embedding model on pairs of the examples, then fits a
classification head on the embeddings. Useful when labelling hundreds of
examples is not an option. The prediction and the scores are separate steps.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Draw `per_label` examples of each label, the same ones every run | `swaleio/duckdb` | `cpu-4` |
| Train ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Predict the eval split ([`predict.py`](predict.py)) | `swaleio/transformers` | `a100-1` |
| Compute accuracy, per-class F1 and macro F1 | `swaleio/duckdb` | `cpu-4` |
| Upload the classifier, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** training. SetFit's two stages, contrastive
fine-tuning of the embedding model and fitting the head, both run inside one
`Trainer.train()` call.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence-embedding model SetFit starts from. |
| `train_data`, `eval_data` | the train and validation splits of `google-research-datasets/poem_sentiment` | Parquet files or globs, as DuckDB paths. |
| `text_column`, `label_column` | `verse_text`, `label` | Columns holding the text and the label number. |
| `labels` | `negative,positive,no_impact,mixed` | Label names in label-number order. |
| `per_label` | `16` | Training examples per label. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the classifier to. |

The download and the upload read the secret `hf_token`.

## Output

The classifier in `model/` on the workspace, the predictions in
`predictions.parquet`, and `metrics.json` with accuracy and macro F1.

## Licenses

- Model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0.
- Dataset: [google-research-datasets/poem_sentiment](https://huggingface.co/datasets/google-research-datasets/poem_sentiment), CC BY 4.0.
- Packages the GPU steps install: SetFit, Sentence Transformers and evaluate (Apache-2.0), scikit-learn, SciPy, joblib, threadpoolctl and cloudpickle (BSD-3-Clause) and narwhals (MIT).
