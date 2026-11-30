# Classify images with a vision-language model

Labels every image in a dataset with one of a fixed set of labels by asking a
vision-language model about it, through vLLM's offline batch inference. Each
image travels inside its request as a base64 data URL, and vLLM's structured
outputs hold each answer to one of the labels. When the images already carry
labels, a last step measures agreement and prints a confusion table.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Write one request per image, with the image inline | `swaleio/duckdb` | `cpu-4` |
| Label | `swaleio/vllm-batch` | `a100-1` |
| Join labels to the images' other columns, count each label, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Measure agreement with existing labels, when `gold_column` is set | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task; only labelling holds a GPU.

A small model asked cold does poorly on a specialised task: on the beans test
split, `Qwen2-VL-2B-Instruct` calls almost every leaf healthy and agrees with
the labels about a third of the time. Use a larger model, or fine-tune one with
the [image classification](../image-classification) workflow.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2-VL-2B-Instruct` | Vision-language model on the Hub that vLLM serves. |
| `images` | the test split of `AI-Lab-Makerere/beans` | Parquet file or glob with a Hugging Face Image column, as a DuckDB path. |
| `image_column` | `image` | The Image column: a struct whose `bytes` field holds the encoded image. |
| `image_type` | `image/jpeg` | Media type of the encoded images. |
| `labels` | `angular_leaf_spot,bean_rust,healthy` | Labels the model chooses from, separated by commas. |
| `instruction` | a question about bean leaves | What the model is asked about each image. |
| `gold_column` | `labels` | Column of existing labels, as positions in `labels` from 0; empty skips the comparison. |
| `limit` | `1000` | Number of images to label. |
| `hub_repo` | empty | Hub dataset repo to upload `labels.parquet` to. |

The model download and the upload read the secret `hf_token`.

## Output

`labels.parquet` on the workspace: every column but the image, a `custom_id`
and the model's `llm_label`.

## Licenses of the defaults

- Model: [Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct), Apache-2.0.
- Dataset: [AI-Lab-Makerere/beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans), MIT.
