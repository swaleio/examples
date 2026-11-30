# Serve a GGUF model

Serves a quantized model with llama.cpp's server and asks it a list of
questions, timing each answer. llama.cpp runs a 4-bit model of a few billion
parameters at a usable speed on a CPU compute type, so this workflow needs no
GPU; give the server `a100-1` instead and it offloads the model to the GPU.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the GGUF file | `swaleio/hf-download` | `cpu-4` |
| Serve the model, as a runner | `swaleio/llamacpp-server` | `cpu-16` |
| Wait for the server, checking every 5 seconds | `swaleio/http-request` | `cpu-4` |
| Ask the questions, one at a time, and time each answer | `swaleio/python-3-13` | `cpu-4` |

Every step is its own task. The questions are asked by a short Python script
inside the workflow that uses only the standard library; when it is done, the
platform stops the server.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `repo` | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | Hub repo holding the GGUF file. |
| `file` | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | The file to serve. |
| `questions` | three questions | The questions, as a JSON array of strings. |

The download reads the secret `hf_token`.

## Output

`answers.jsonl` on the workspace, with each question, answer and the seconds
it took.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), Apache-2.0.
