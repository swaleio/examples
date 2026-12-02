# Train maths reasoning with GRPO

Trains a model to solve maths word problems with group relative policy
optimization. For each question the model writes several answers;
TRL's `accuracy_reward` gives 1 to the answers whose final result matches the
reference, checked with `math-verify`, and the model learns to favour them. The
base model and the trained model are both scored on GSM8K's test split.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Turn GSM8K questions into chat prompts and reference solutions | `swaleio/duckdb` | `cpu-4` |
| Write the training config | `swaleio/bash` | `cpu-4` |
| Train | `swaleio/trl-grpo` | `a100-1` |
| Evaluate the base model, and the trained model | `swaleio/lm-eval` | `a100-1` each |
| Compare the two scores | `swaleio/duckdb` | `cpu-4` |
| Upload the trained model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. The base model is scored while the other model
trains.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-0.5B-Instruct` | Chat model to train; all of its weights are trained. |
| `train_questions` | `2000` | GSM8K training questions to train on. |
| `hub_repo` | empty | Hugging Face model repo to upload the trained model to. |

Training, the base model's evaluation and the upload read the secret
`hf_token`.

## Output

The trained model in `trained/` on the workspace, the scores in `eval-base/`
and `eval-trained/`, and the comparison in the last task's log.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0.
- Dataset: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
