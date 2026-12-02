# Label a text dataset with an LLM

Labels every text in a dataset with one of a fixed set of labels, using a chat
model through vLLM's offline batch inference. vLLM's structured outputs hold
each answer to one of the labels, so no answer needs cleaning. When the texts
already carry labels, a last step measures how often the model agrees with them
and prints a confusion table.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Write one labelling request per text | `swaleio/duckdb` | `cpu-4` |
| Label | `swaleio/vllm-batch` | `a100-1` |
| Join labels to texts, count each label, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Measure agreement with existing labels, when `gold_column` is set | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task; only labelling holds a GPU.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-1.5B-Instruct` | Chat model on the Hugging Face Hub. |
| `texts` | the test split of `google-research-datasets/poem_sentiment` | Parquet file or glob, as a DuckDB path. |
| `text_column` | `verse_text` | Column holding each text. |
| `labels` | `negative,positive,no_impact,mixed` | Labels the model chooses from, separated by commas. |
| `instruction` | a sentiment instruction | What the model is told before each text. |
| `gold_column` | `label` | Column of existing labels, given as each label's position in `labels` from 0; empty skips the comparison. |
| `limit` | `1000` | Number of texts to label. |
| `hub_repo` | empty | Hugging Face dataset repo to upload `labels.parquet` to. |

The model download and the upload read the secret `hf_token`.

## Output

`labels.parquet` on the workspace: every column of the texts, a `custom_id`
and the model's `llm_label`.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache-2.0.
- Dataset: [google-research-datasets/poem_sentiment](https://huggingface.co/datasets/google-research-datasets/poem_sentiment), CC BY 4.0. Labels you publish from it carry the same attribution.
