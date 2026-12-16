# Cut a video into a searchable clip dataset

Turns one video into a dataset you can search in words. FFmpeg finds the points
where the picture changes and cuts a clip at each one; a vision-language model
gives every clip a title, a sentence and tags; a second model puts the clips
and your queries in the same space; and a last step answers each query with the
clips closest to it.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the describer, and the embedder, in parallel | `swaleio/hf-download` | `cpu-4` |
| Fetch the video and find its scene changes | `swaleio/ffmpeg` | `cpu-4` |
| Turn the scene changes into clips, and export the list | `swaleio/python-3-13` | `cpu-4` |
| For each clip: cut it and take a frame from its middle | `swaleio/ffmpeg` | `cpu-4` each |
| Write one request per clip, with its frame inline | `swaleio/duckdb` | `cpu-4` |
| Describe the clips | `swaleio/vllm-batch` | `a100-1` |
| Embed the clips and the queries ([`embed_clips.py`](embed_clips.py)) | `swaleio/transformers` | `a100-1` |
| Build the dataset and answer the queries | `swaleio/duckdb` | `cpu-4` |

**What stays one script:** the embedding, which holds one model on a GPU and
puts both the clips' pictures and the queries' sentences through it.

**The clips come from the video, not from a setting.** FFmpeg reports every
frame that differs enough from the one before it; each of those starts a clip,
unless it comes sooner than `min_seconds` after the last one, which folds a
flicker into the clip before it. The run then creates one cutting task per
clip, so a longer video simply makes more tasks.

**Why a search works at all:** the embedder was trained to put a picture and a
sentence describing it near each other, so a query's vector can be compared
with a clip's frame without the words ever meeting the picture. The
descriptions are written by the other model and kept in the dataset, so the
clips can also be searched as plain text.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `video_url` | the Sintel trailer | URL or workspace path of the video. |
| `seconds` | `0` | Seconds taken from the start; zero takes all of it. |
| `scene_threshold` | `0.3` | How much a frame must differ to start a new clip, from 0 to 1. |
| `min_seconds` | `1.5` | Shortest clip to keep. |
| `describer` | `Qwen/Qwen3-VL-2B-Instruct` | Vision-language model that titles and describes the clips. |
| `embedder` | `google/siglip2-base-patch16-224` | Model that embeds pictures and sentences together. |
| `queries` | three sentences about the trailer | Sentences to search with, as a JSON array. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the dataset to, as `data/train.parquet`. |

The downloads and the upload read the secret `hf_token`.

## Output

On the workspace: every clip as its own MP4 in `clips/`, the frame that stands
for it in `frames/`, and `clips.parquet` with each clip's start, length, title,
description, tags and vector. The clip list and the answers to each query are
in the last step's log.

## Licenses of the defaults

- Describer: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), Apache-2.0.
- Embedder: [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224), Apache-2.0.
- Video: the [Sintel](https://durian.blender.org) trailer, © Blender Foundation, CC BY 3.0.
