# Fine-tune an encoder for token classification

Fine-tunes an encoder model to tag named entities, word by word, and scores it
the way named-entity recognition is usually scored: an entity counts only when
its type and its exact span of words are right. The default data is WIESP 2022,
entities such as instruments, missions and organizations in astrophysics
papers.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Prepare the splits, count the most frequent entity types | `swaleio/duckdb` | `cpu-4` |
| Tokenize and align each word's tag to its first sub-word token ([`preprocess.py`](preprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Tag the eval split ([`predict.py`](predict.py)) | `swaleio/transformers` | `a100-1` |
| Score entities: precision, recall and F1, overall and per type ([`score.py`](score.py)) | `swaleio/python-3-13` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU. The scorer uses only Python's
standard library.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `google-bert/bert-base-cased` | Encoder model whose tokenizer accepts text split into words. |
| `train_data`, `eval_data` | the train and validation splits of `adsabs/WIESP2022-NER` | Parquet files or globs, as DuckDB paths. |
| `tokens_column` | `tokens` | Column holding each sentence as a list of words. |
| `tags_column` | `ner_tags` | Column holding the IOB2 tags, such as `B-Telescope`. |
| `epochs` | `4` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, each sentence's gold and
predicted tags in `predictions.jsonl`, and the scores in `metrics.json`.

## Licenses

- Model: [google-bert/bert-base-cased](https://huggingface.co/google-bert/bert-base-cased), Apache-2.0.
- Dataset: [adsabs/WIESP2022-NER](https://huggingface.co/datasets/adsabs/WIESP2022-NER), CC BY 4.0.
- Packages the tokenize step installs: Transformers, Tokenizers, Datasets, SentencePiece and the Hugging Face Hub client, Apache-2.0.
