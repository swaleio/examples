# Caption a video

Describes a video in words. FFmpeg takes one frame every few seconds, a
vision-language model writes a one-sentence caption of each frame, and the same
model then reads the timed captions and summarizes the whole video in a
paragraph.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Extract one frame every `seconds_per_frame` seconds | `swaleio/ffmpeg` | `cpu-4` |
| Write one caption request per frame, with the frame inline | `swaleio/duckdb` | `cpu-4` |
| Caption the frames | `swaleio/vllm-batch` | `a100-1` |
| Join captions to their times, write the summary request | `swaleio/duckdb` | `cpu-4` |
| Summarize the video | `swaleio/vllm-batch` | `a100-1` |
| Write the summary out and print it | `swaleio/duckdb` | `cpu-4` |

Every step is its own task.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `video_url` | the Sintel trailer | URL or workspace path of the video; anything FFmpeg reads. |
| `seconds_per_frame` | `4` | Seconds between captioned frames. |
| `model` | `Qwen/Qwen2-VL-2B-Instruct` | Vision-language model on the Hugging Face Hub. |

The download reads the secret `hf_token`.

## Output

`captions.parquet` on the workspace, with `frame`, `second` and `caption`, and
the summary in `summary.txt`.

## Licenses of the defaults

- Model: [Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct), Apache-2.0.
- Video: the [Sintel](https://durian.blender.org) trailer, © Blender Foundation, CC BY 3.0.
