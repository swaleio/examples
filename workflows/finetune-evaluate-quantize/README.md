# Fine-tune, evaluate, quantize and publish

The whole path from a base model to a quantized file that runs on a laptop:
supervised fine-tuning with TRL, a benchmark score with lm-evaluation-harness,
conversion to GGUF, 4-bit quantization with llama.cpp, and an upload to the
Hugging Face Hub. Evaluation and conversion run side by side once training is done.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Write the training config | `swaleio/bash` | `cpu-4` |
| Fine-tune the whole model | `swaleio/trl-sft` | `a100-1` |
| Make the tokenizer config readable by the converter | `swaleio/python-3-13` | `cpu-4` |
| Evaluate | `swaleio/lm-eval` | `a100-1` |
| Convert to a 16-bit GGUF file | `swaleio/llamacpp-convert` | `cpu-4` |
| Quantize | `swaleio/llamacpp-quantize` | `cpu-4` |
| Upload the quantized file, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. The tokenizer step exists because Transformers 5,
which trains the model, saves `extra_special_tokens` in a form the converter's
Transformers 4 cannot read; the step removes that key, whose tokens are also
in `tokenizer.json`.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-0.5B-Instruct` | Model to fine-tune. All of its weights are trained. |
| `dataset` | `HuggingFaceH4/ultrafeedback_binarized` | Hugging Face dataset with a `messages` column. |
| `split` | `train_sft[:5000]` | Split, or slice of one, to train on. |
| `eval_tasks` | `gsm8k` | lm-evaluation-harness tasks, separated by commas. |
| `preset` | `Q4_K_M` | llama.cpp quantization preset. |
| `hub_repo` | empty | Hugging Face model repo to upload the quantized file to. |

Training and the upload read the secret `hf_token`.

## Output

On the workspace: the fine-tuned model in `sft/`, the scores in `eval/`, and
`release/model-<preset>.gguf`.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0. The fine-tuned model keeps it.
- Training data: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized), MIT.
- Evaluation data, which lm-evaluation-harness downloads: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT. Other tasks bring their own datasets and licenses.
