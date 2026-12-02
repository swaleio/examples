# Distill a larger model into a smaller one

Teaches a small model to behave like a larger one of the same family on your
prompts. The student answers maths prompts and learns to match the teacher's
word-by-word distribution over the answer; the student is scored on GSM8K's
test split before and after.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Turn GSM8K questions into chat prompts | `swaleio/duckdb` | `cpu-4` |
| Write the training config | `swaleio/bash` | `cpu-4` |
| Distill | `swaleio/trl-distillation` | `a100-1` |
| Evaluate the student before, and after | `swaleio/lm-eval` | `a100-1` each |
| Compare the two scores | `swaleio/duckdb` | `cpu-4` |
| Upload the distilled student, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. The student's first score is taken while it
trains.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `student` | `Qwen/Qwen2.5-0.5B-Instruct` | Student model; all of its weights are trained. |
| `teacher` | `Qwen/Qwen2.5-1.5B-Instruct` | Teacher model; it must share the student's vocabulary. |
| `train_prompts` | `4000` | GSM8K training questions to distill on. |
| `hub_repo` | empty | Hugging Face model repo to upload the student to. |

Training, the first evaluation and the upload read the secret `hf_token`.

## Output

The distilled student in `student/` on the workspace, the scores in
`eval-before/` and `eval-after/`, and the comparison in the last task's log.

## Licenses of the defaults

- Models: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache-2.0.
- Dataset: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
