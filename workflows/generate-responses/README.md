# Generate responses over a dataset

Answers every prompt in a dataset with a chat model, through vLLM's offline
batch inference, and saves each prompt beside its answer as Parquet. Point
`prompts` at any Parquet file on the Hugging Face Hub and `prompt_column` at the
column that holds the prompts.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Write the requests: number the prompts and turn each into an OpenAI batch request | `swaleio/duckdb` | `cpu-4` |
| Generate the answers | `swaleio/vllm-batch` | `a100-1` |
| Join answers to prompts, count how each answer ended, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task; only generation holds a GPU.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-1.5B-Instruct` | Chat model on the Hugging Face Hub. |
| `prompts` | `hf://datasets/openai/gsm8k/main/test-*.parquet` | Parquet file or glob with the prompts, as a DuckDB path. |
| `prompt_column` | `question` | Column that holds each prompt. |
| `limit` | `200` | Number of prompts to answer. |
| `max_tokens` | `512` | Longest answer, in tokens. |
| `hub_repo` | empty | Hugging Face dataset repo to upload `responses.parquet` to; empty keeps it on the workspace. |

The model download and the upload read the secret `hf_token`; the upload needs
a token with write access.

## Output

`responses.parquet` on the workspace: every column of the prompts file, a
`custom_id`, the `response` and its `finish_reason` (`stop`, or `length` when
the answer hit `max_tokens`).

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache-2.0.
- Dataset: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
