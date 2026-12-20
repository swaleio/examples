# Generate images and keep the best one per prompt

Generates several images for every prompt with a text-to-image model, scores
each image with a vision-language model, and keeps the best one per prompt. The
prompts are split into shards that generate on separate GPUs at the same time,
and each image has its own seed, so a run can be repeated image for image. The
judge sees each image with its prompt and answers with a score from 1 to 10,
which vLLM's structured outputs hold to a number.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the image model, and the judge, in parallel | `swaleio/hf-download` | `cpu-4` |
| Pick the prompts | `swaleio/duckdb` | `cpu-4` |
| For each shard: generate `images_per_prompt` images per prompt ([`generate.py`](generate.py)) | `swaleio/transformers` | `a100-1` each |
| Write one judge request per image, with the image inline | `swaleio/duckdb` | `cpu-4` |
| Score the images | `swaleio/vllm-batch` | `a100-1` |
| Keep the best image per prompt, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the generation loop over a shard's prompts, which
holds the pipeline on one GPU and writes each image as soon as it is made.

The last step prints how the scores spread and the mean score of all images
next to the mean of the kept ones. Any model that loads with diffusers'
`DiffusionPipeline` can take the default's place; set `steps` and `guidance` to
what its model card gives.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `black-forest-labs/FLUX.2-klein-4B` | Text-to-image model on the Hugging Face Hub, in the diffusers layout. |
| `model_files` | the diffusers folders | Files of the model to download, as comma-separated glob patterns. |
| `steps` | `4` | Denoising steps per image. |
| `guidance` | `1.0` | Guidance scale. |
| `size` | `1024` | Width and height of each image, in pixels. |
| `judge` | `Qwen/Qwen3-VL-8B-Instruct` | Vision-language model that scores the images. |
| `prompts` | the prompts of `nateraw/parti-prompts` | Parquet file or glob, as a DuckDB path. |
| `prompt_column` | `Prompt` | Column holding each prompt. |
| `limit` | `32` | Number of prompts, picked by a hash of their text. |
| `images_per_prompt` | `4` | Images per prompt, each with its own seed. |
| `shards` | `["0", "1"]` | One generation task per element. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the best images to, as `data/train.parquet`. |

The downloads and the upload read the secret `hf_token`.

## Output

On the workspace: every image in `images/`, each image's score in
`scores.parquet`, and `best.parquet`, one row per prompt with its best image in
the shape of a Hugging Face `Image` column, its seed and its score.

## Licenses of the defaults

- Image model: [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), Apache-2.0.
- Judge: [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), Apache-2.0.
- Prompts: [nateraw/parti-prompts](https://huggingface.co/datasets/nateraw/parti-prompts), Apache-2.0.
- Package the generation step installs: diffusers (Apache-2.0).
