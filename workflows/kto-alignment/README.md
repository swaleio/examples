# Align a model with KTO

Aligns a chat model with Kahneman-Tversky optimization, which learns from
single answers marked good or bad rather than from pairs, then checks that it
helped. TRL splits each preference pair of the default data into a good and a
bad answer. The base model and the aligned model both answer
the same held-out prompts, a judge model compares each pair of answers without
knowing which model wrote which, and the last step reports how often the
aligned model wins.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Write the training config | `swaleio/bash` | `cpu-4` |
| Fetch the base model, and the judge | `swaleio/hf-download` | `cpu-4` |
| Align the model | `swaleio/trl-kto` | `a100-1` |
| Write the held-out requests | `swaleio/duckdb` | `cpu-4` |
| Answer with the base model, and with the aligned model | `swaleio/vllm-batch` | `a100-1` each |
| Pair the answers, alternating their order, and write the judge requests | `swaleio/duckdb` | `cpu-4` |
| Judge each pair | `swaleio/vllm-batch` | `a100-1` |
| Count wins, losses and ties | `swaleio/duckdb` | `cpu-4` |
| Upload the aligned model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. The base model answers while the aligned one is
still training.

The whole model is trained, not a LoRA adapter, so vLLM can serve the result as
it is. A 0.5B model trains on one A100 this way; for larger models, add
`use_peft: true` to the config and merge the adapter before answering.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-0.5B-Instruct` | Chat model to align. |
| `judge` | `Qwen/Qwen3-8B` | Judge model. |
| `train_split` | `train_prefs[:10000]` | Pairs of `HuggingFaceH4/ultrafeedback_binarized` to train on. |
| `eval_prompts` | `200` | Held-out prompts, from its `test_prefs` split. |
| `hub_repo` | empty | Hugging Face model repo to upload the aligned model to. |

The downloads, the training and the upload read the secret `hf_token`.

## Output

The aligned model in `aligned/` on the workspace, each judged pair in
`verdicts.parquet`, and the win rate in the last task's log.

## Licenses of the defaults

- Models: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), Apache-2.0.
- Dataset: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized), MIT.
