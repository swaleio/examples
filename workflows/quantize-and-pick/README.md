# Quantize a model and pick the best preset

Finds the smallest quantized version of a model that still holds up. The model
is converted to a 16-bit GGUF file once; then each quantization preset is
made, measured for perplexity on the same text and benchmarked for speed in its
own tasks, all presets at the same time. A last step compares every preset's
size and perplexity with the 16-bit file's and keeps the smallest one whose
perplexity rose by no more than `max_increase` percent.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Write the measuring text | `swaleio/duckdb` | `cpu-4` |
| Make the output folders | `swaleio/bash` | `cpu-4` |
| Convert to a 16-bit GGUF file | `swaleio/llamacpp-convert` | `cpu-4` |
| Measure the 16-bit file's perplexity | `swaleio/llamacpp-perplexity` | `a100-1` |
| For each preset: quantize | `swaleio/llamacpp-quantize` | `cpu-4` |
| For each preset: measure perplexity, and benchmark speed | `swaleio/llamacpp-perplexity`, `swaleio/llamacpp-bench` | `a100-1` each |
| Compare sizes and perplexities, pick the preset | `swaleio/duckdb` | `cpu-4` |
| Stage the chosen file | `swaleio/bash` | `cpu-4` |
| Upload it, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. The pick reads perplexity from the log file
`llamacpp-perplexity` writes. `llama-bench` prints its speeds only to its task
log, so they are there to read but do not take part in the pick.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-1.5B-Instruct` | Model to quantize. |
| `presets` | `["Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]` | llama.cpp presets to try, as a JSON array. |
| `max_increase` | `5` | Largest perplexity increase over the 16-bit file the chosen preset may have, in percent. |
| `hub_repo` | empty | Hugging Face model repo to upload the chosen file to. |

The download and the upload read the secret `hf_token`.

## Output

Every GGUF file in `gguf/` on the workspace, the perplexity logs in `logs/`,
and the chosen file in `release/`. The comparison table is in the pick task's
log.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache-2.0.
- Measuring text: questions and answers of [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
