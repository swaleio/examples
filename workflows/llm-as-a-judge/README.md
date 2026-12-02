# Score answers with an LLM as a judge

Scores a model's answers with a stronger model. The model under test answers
every prompt; the judge reads each prompt and answer and rates the answer from
1 to 10; a last step prints the mean, the median and a histogram of the scores.
Run it on two models to compare them, or before and after a fine-tune.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the model, and the judge, in parallel | `swaleio/hf-download` | `cpu-4` |
| Write one answer request per prompt | `swaleio/duckdb` | `cpu-4` |
| Answer | `swaleio/vllm-batch` | `a100-1` |
| Join answers to prompts, write one judge request per answer | `swaleio/duckdb` | `cpu-4` |
| Judge | `swaleio/vllm-batch` | `a100-1` |
| Summarize the scores | `swaleio/duckdb` | `cpu-4` |

Every step is its own task. vLLM's structured outputs hold the judge to a
number from 1 to 10, and its thinking is turned off, so it answers at once.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-1.5B-Instruct` | Model whose answers are judged. |
| `judge` | `Qwen/Qwen3-8B` | Judge model. |
| `prompts` | the `test_prefs` split of `HuggingFaceH4/ultrafeedback_binarized` | Parquet file or glob, as a DuckDB path. |
| `prompt_column` | `prompt` | Column holding each prompt. |
| `limit` | `300` | Number of prompts. |
| `max_tokens` | `1024` | Longest answer. |

The downloads read the secret `hf_token`.

## Output

`scored.parquet` on the workspace: each prompt, answer and score. The summary
is in the last task's log.

## Licenses of the defaults

- Models: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), Apache-2.0.
- Dataset: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized), MIT.
