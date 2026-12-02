# Merge two fine-tunes

Combines two fine-tunes of the same base model into one, without training. A
TIES merge keeps the largest changes each fine-tune made to the base weights,
settles their disagreements by sign, and adds them back to the base. The
merge and both parents are then scored on the same benchmark, side by side, so
you can see what the merge kept. The defaults merge Qwen's chat model with
NuMind's extraction model, both fine-tuned from Qwen2.5-0.5B.

Both fine-tunes must come from `base` itself. A model built by long further
pretraining has moved too far from it: Qwen2.5-Coder-0.5B-Instruct, merged
with Qwen2.5-0.5B-Instruct this way, answered maths questions with strings of
zeros.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Write the merge config | `swaleio/bash` | `cpu-4` |
| Merge | `swaleio/mergekit` | `cpu-4` |
| Evaluate the merge, and each parent | `swaleio/lm-eval` | `a100-1` each |
| Compare the three scores | `swaleio/duckdb` | `cpu-4` |
| Upload the merge, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task; the parents are scored while the merge runs. The
merge itself runs on the CPU.

Merge only models whose licenses allow it, and give the merge a license that
respects both parents.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `base` | `Qwen/Qwen2.5-0.5B` | Base model of both fine-tunes. |
| `model_a` | `Qwen/Qwen2.5-0.5B-Instruct` | First fine-tune; the merge takes its tokenizer and chat template. |
| `model_b` | `numind/NuExtract-1.5-tiny` | Second fine-tune: NuMind's model for extracting structured data from text. |
| `eval_task` | `gsm8k` | lm-evaluation-harness task to score them on. |
| `hub_repo` | empty | Hugging Face model repo to upload the merge to. |

The merge, the parents' evaluations and the upload read the secret `hf_token`.

## Output

The merged model in `merged/` on the workspace, with a model card recording the
merge config, the scores in `eval/`, and the comparison in the last task's log.

## Licenses of the defaults

- Models: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) and [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0; [numind/NuExtract-1.5-tiny](https://huggingface.co/numind/NuExtract-1.5-tiny), MIT. The merge carries both: Apache-2.0, keeping NuExtract's MIT notice.
- Evaluation data: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
- The merge runs [mergekit](https://github.com/arcee-ai/mergekit), LGPL-3.0, inside `swaleio/mergekit`.
