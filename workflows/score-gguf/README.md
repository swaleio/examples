# Score a GGUF model on a CPU

Measures how well a quantized model answers, and how fast, in the exact GGUF
file you would ship. llama.cpp serves the model on a CPU compute type, several
client tasks answer GSM8K maths questions through that one server at the same
time, and the last step checks each answer against the reference and reports
the accuracy and the tokens per second.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the GGUF file | `swaleio/hf-download` | `cpu-4` |
| Split the questions into shards | `swaleio/duckdb` | `cpu-4` |
| Serve the model, as a runner | `swaleio/llamacpp-server` | `cpu-16` |
| Wait for the server, checking every 5 seconds | `swaleio/http-request` | `cpu-4` |
| Answer each shard, one client task per shard, all at once | `swaleio/python-3-13` | `cpu-4` each |
| Check the answers and report accuracy and speed | `swaleio/duckdb` | `cpu-4` |

Every step is its own task. The server answers 4 requests at once, so the
default 4 shards keep it busy; when they are done, the platform stops it. Each
client is a short Python script inside the workflow that uses only the standard
library. The server needs no GPU; give it `a100-1` instead and llama.cpp
offloads the model to the GPU.

The model is asked to reason step by step and put its final answer within
`\boxed{}`, the form Qwen's models are trained to answer maths in. The score
takes the number in its last `\boxed{}`, or the last number in its reply when
it has none, and the report also says how often it boxed its answer.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `repo` | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | Hugging Face repo holding the GGUF file. |
| `file` | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | The file to score. |
| `questions` | `200` | Questions from GSM8K's test split to answer. |
| `shards` | `["0", "1", "2", "3"]` | One client task per element. |

The download reads the secret `hf_token`.

## Output

`scored.parquet` on the workspace, with each question, the reference answer,
the model's reply, the number taken from it and whether it is correct, and the
summary in the last task's log.

## Licenses of the defaults

- Model: [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), Apache-2.0.
- Dataset: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
