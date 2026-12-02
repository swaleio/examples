# Detect objects with a vision-language model

Finds chosen objects in every image without training a detector. A
vision-language model answers each image with a JSON list of bounding boxes,
which a JSON schema enforces. DuckDB scales the boxes to pixels and compares
how many of each object the model found with how many the dataset annotates,
and a Python step draws the boxes on a few sample images.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Write one request per image, with the image inline and the JSON schema of the answer | `swaleio/duckdb` | `cpu-4` |
| Detect | `swaleio/vllm-batch` | `a100-1` |
| Parse the boxes, scale them to pixels, count them per label | `swaleio/duckdb` | `cpu-4` |
| Compare the counts with the annotations | `swaleio/duckdb` | `cpu-4` |
| Draw the boxes on sample images | `swaleio/python-3-13` | `cpu-4` |

Every step is its own task. An answer that reaches the token limit before its
JSON closes is counted and left out.

The comparison shows how the model's idea of an object matches the dataset's:
on the default images, the model and the annotations agree on hard hats, while
the annotations mark only some of the people and vests in each picture.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen3-VL-2B-Instruct` | Vision-language model that answers with boxes as JSON, on a 0 to 1000 grid. |
| `images` | the test split of `keremberke/construction-safety-object-detection` | Parquet file or glob with a Hugging Face Image column, as a DuckDB path. |
| `objects` | `person, hardhat, safety vest` | What to find, separated by commas. |
| `limit` | `200` | Number of images. |
| `samples` | `8` | Number of images to draw the boxes on. |

The comparison step lists the default dataset's classes; for other images,
edit that step or leave its numbers aside. The download reads the secret
`hf_token`.

## Output

`detections.parquet` on the workspace, one row per box with its label and pixel
corners, and the drawn samples in `samples/`.

## Licenses of the defaults

- Model: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), Apache-2.0.
- Dataset: [keremberke/construction-safety-object-detection](https://huggingface.co/datasets/keremberke/construction-safety-object-detection), CC BY 4.0.
- Packages the draw step installs: DuckDB (MIT) and Pillow (MIT-CMU).
