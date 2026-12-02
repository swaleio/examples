# Train a reward model

Trains a reward model, the scorer that RLHF methods and best-of-n sampling
rank answers with, on human preference pairs, then measures it on pairs it did
not see: how often it scores the preferred answer above the other one, and by
how much on average.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Write the training config | `swaleio/bash` | `cpu-4` |
| Train the reward model | `swaleio/trl-reward` | `a100-1` |
| Score the held-out pairs | `swaleio/transformers` | `a100-1` |
| Upload the reward model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. The scoring step is a short Python script inside the
workflow, run by the `transformers` task.

The result can drive `swaleio/trl-grpo` or `swaleio/trl-rloo` through
`reward_model_name_or_path`.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-0.5B-Instruct` | Model the reward model starts from; all of its weights are trained. |
| `train_split` | `train_prefs[:20000]` | Pairs of `HuggingFaceH4/ultrafeedback_binarized` to train on. |
| `eval_pairs` | `1000` | Held-out pairs, from its `test_prefs` split. |
| `hub_repo` | empty | Hugging Face model repo to upload the reward model to. |

Training and the upload read the secret `hf_token`.

## Output

The reward model in `reward-model/` on the workspace, each held-out pair's two
rewards in `reward-scores.jsonl`, and the accuracy and mean margin in
`reward-metrics.json`.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0.
- Dataset: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized), MIT.
