# Fine-tune a translation model

Fine-tunes a translation model on sentence pairs, then translates every
held-out sentence and scores the translations with BLEU and chrF. The default
fine-tunes a German-to-English Marian model on WMT24++ pairs, a small,
recent and carefully translated set.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Prepare the splits, leaving out pairs flagged as bad | `swaleio/duckdb` | `cpu-4` |
| Tokenize sources and targets ([`preprocess.py`](../summarization/preprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train ([`train.py`](../summarization/train.py)) | `swaleio/transformers` | `a100-1` |
| Translate the eval sentences, with beam search ([`generate.py`](../summarization/generate.py)) | `swaleio/transformers` | `a100-1` |
| Score BLEU and chrF ([`score.py`](../summarization/score.py)) | `swaleio/python-3-13` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

The scripts are the [summarisation](../summarization) workflow's.

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Helsinki-NLP/opus-mt-de-en` | Translation model to fine-tune. |
| `pairs` | the English–German file of `google/wmt24pp` | JSON Lines or Parquet file of pairs, as a DuckDB path. |
| `source_column`, `target_column` | `target`, `source` | Columns holding the sentence to translate and its reference: WMT24++ translates English into German, so its German `target` is the source here. |
| `eval_rows` | `160` | Pairs held out for evaluation; the rest train. |
| `prefix` | empty | Text put before every source, for models that expect one. |
| `epochs` | `3` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`. The prepare step reads
WMT24++'s `is_bad_source`, `document_id` and `segment_id` columns; edit it for
other data.

## Output

The fine-tuned model in `model/` on the workspace, each eval sentence's
reference and translation in `predictions.parquet`, and BLEU and chrF in
`metrics.json`.

## Licenses

- Model: [Helsinki-NLP/opus-mt-de-en](https://huggingface.co/Helsinki-NLP/opus-mt-de-en), Apache-2.0.
- Dataset: [google/wmt24pp](https://huggingface.co/datasets/google/wmt24pp), Apache-2.0.
- Packages the steps install: Transformers, Tokenizers, Datasets, SentencePiece and the Hugging Face Hub client to tokenize, and sacrebleu and PyArrow to score, with their dependencies, all under permissive licenses (Apache-2.0, BSD, MIT and PSF).
