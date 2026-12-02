# Generate synthetic chain-of-thought data

Builds a reasoning dataset for fine-tuning. A reasoning model solves each
question step by step; a second model, the judge, compares each solution's
final answer with the reference answer; and the solutions judged correct are
kept as chat-format training rows. Solutions that ran out of tokens before
finishing are not judged.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the generator, and the judge, in parallel | `swaleio/hf-download` | `cpu-4` |
| Write one solve request per question | `swaleio/duckdb` | `cpu-4` |
| Solve | `swaleio/vllm-batch` | `a100-1` |
| Join solutions to questions, count unfinished ones, write one judge request per finished solution | `swaleio/duckdb` | `cpu-4` |
| Judge | `swaleio/vllm-batch` | `a100-1` |
| Keep the correct solutions as `messages` rows | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. The two GPU steps load different models, so each
holds a GPU only for its own pass.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `generator` | `Qwen/Qwen3-1.7B` | Model that solves, reasoning inside `<think>` tags. |
| `judge` | `Qwen/Qwen3-8B` | Model that checks each final answer; it answers `correct` or `incorrect` only. |
| `questions` | the train split of `openai/gsm8k` | Parquet file or glob, as a DuckDB path. |
| `question_column` | `question` | Column holding each question. |
| `answer_column` | `answer` | Column holding each reference answer. |
| `limit` | `500` | Number of questions. |
| `max_tokens` | `4096` | Longest solution, reasoning included. |
| `hub_repo` | empty | Hugging Face dataset repo to upload `reasoning-sft.parquet` to, as `data/train.parquet`. |

The downloads and the upload read the secret `hf_token`.

## Output

`reasoning-sft.parquet` on the workspace: a `messages` column of user question
and assistant solution, the format `swaleio/trl-sft` trains on.
`solutions.parquet` keeps every solution with its `finish_reason`.

## Licenses of the defaults

- Models: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), Apache-2.0.
- Dataset: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
