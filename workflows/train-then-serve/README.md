# Fine-tune a model then serve it with vLLM

Fine-tunes a small chat model and serves it right away through vLLM's
OpenAI-compatible server, inside the same run. A smoke test waits for the
server, asks one question, and saves the answer; when it is done the platform
stops the server. Add your own consumers of the server, and list them in the
server's `terminate_on`.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Write the training config | `swaleio/bash` | `cpu-4` |
| Fine-tune | `swaleio/trl-sft` | `a100-1` |
| Write the smoke-test request | `swaleio/duckdb` | `cpu-4` |
| Serve the fine-tuned model, as a runner | `swaleio/vllm-serve` | `a100-1` |
| Wait for the server, checking every 5 seconds | `swaleio/http-request` | `cpu-4` |
| Ask the question | `swaleio/http-request` | `cpu-4` |

Every step is its own task.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-0.5B-Instruct` | Model to fine-tune. |
| `dataset` | `HuggingFaceH4/ultrafeedback_binarized` | Hugging Face dataset with a `messages` column. |
| `split` | `train_sft[:5000]` | Split, or slice of one, to train on. |
| `question` | a question about fine-tuning | What the smoke test asks. |

Training reads the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, and the server's answer in
`answer.json`.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0.
- Training data: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized), MIT.
