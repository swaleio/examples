# Fine-tune a model for extractive question answering

Fine-tunes a question-answering model to find the span of a document that
answers a question, here on long COVID-19 research papers, starting from a
model already trained on SQuAD. Documents are much longer than the model's
window, so each is split into overlapping windows; after prediction, the best
span across a question's windows is its answer.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Split questions into train and eval by document | `swaleio/duckdb` | `cpu-4` |
| Split contexts into overlapping windows, label answer positions ([`preprocess.py`](preprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Score every token of every eval window as a start and an end ([`predict.py`](predict.py)) | `swaleio/transformers` | `a100-1` |
| Pick each question's answer from its windows ([`postprocess.py`](postprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Score exact match and F1 ([`score.py`](score.py)) | `swaleio/python-3-13` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU. Picking answers and scoring use
only Python's standard library.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `distilbert/distilbert-base-cased-distilled-squad` | Question-answering model to fine-tune. |
| `data` | `hf://datasets/deepset/covid_qa_deepset@refs%2Fconvert%2Fparquet/covid_qa_deepset/train/*.parquet` | Parquet file or glob of questions in SQuAD form, as a DuckDB path. |
| `eval_every` | `10` | One document in this many is held out, with its questions. |
| `epochs` | `2` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, each eval question's answer
and references in `answers.jsonl`, and exact match and F1 in `metrics.json`.

## Licenses

- Model: [distilbert/distilbert-base-cased-distilled-squad](https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad), Apache-2.0.
- Dataset: [deepset/covid_qa_deepset](https://huggingface.co/datasets/deepset/covid_qa_deepset), Apache-2.0.
- Packages the windowing step installs: Transformers, Tokenizers, Datasets, SentencePiece and the Hugging Face Hub client, Apache-2.0.
