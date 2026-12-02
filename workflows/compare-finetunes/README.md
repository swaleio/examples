# Compare two fine-tunes

Trains the same model twice on the same data, with two learning rates, as two
tasks that run at the same time; scores both fine-tunes on one benchmark; and
prints the scores side by side. Swap the learning rates for any other setting
in the config the first task writes.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Write the two training configs | `swaleio/bash` | `cpu-4` |
| Fine-tune A, and B, in parallel | `swaleio/trl-sft` | `a100-1` each |
| Evaluate A, and B, each as soon as its training ends | `swaleio/lm-eval` | `a100-1` each |
| Read both results and compare them | `swaleio/duckdb` | `cpu-4` |

Every step is its own task. The two branches hold a GPU each while they run.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-0.5B-Instruct` | Model to fine-tune. |
| `dataset` | `HuggingFaceH4/ultrafeedback_binarized` | Hugging Face dataset with a `messages` column. |
| `split` | `train_sft[:5000]` | Split, or slice of one, to train on. |
| `learning_rate_a` | `1.0e-5` | Learning rate of fine-tune A. |
| `learning_rate_b` | `5.0e-5` | Learning rate of fine-tune B. |
| `eval_task` | `gsm8k` | The lm-evaluation-harness task both are scored on. |

Training reads the secret `hf_token`.

## Output

The two fine-tuned models in `sft-a/` and `sft-b/` on the workspace, their
scores in `eval-a/` and `eval-b/`, and a table of every metric of `eval_task`
for both in the last task's log.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0.
- Training data: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized), MIT.
- Evaluation data: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
