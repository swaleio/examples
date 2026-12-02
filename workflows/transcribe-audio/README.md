# Transcribe audio

Transcribes a list of audio or video files with whisper.cpp. Each file is
converted to 16 kHz mono WAV with FFmpeg and transcribed in its own pair of
tasks, all files at the same time, into plain text and SubRip, WebVTT and JSON
subtitles. A last step gathers each file's text and subtitles into one Parquet
file.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the whisper.cpp model | `swaleio/hf-download` | `cpu-4` |
| For each file: convert it to 16 kHz mono WAV | `swaleio/ffmpeg` | `cpu-4` |
| For each file: transcribe it | `swaleio/whisper-cpp` | `a100-1` |
| Gather the transcripts into `transcripts.parquet` | `swaleio/duckdb` | `cpu-4` |

Every step is its own task. whisper.cpp also runs on a CPU compute type, many
times slower; give the transcribe task `cpu-16` and a smaller model, such as
`ggml-base.en.bin`, to transcribe without a GPU.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `media_urls` | three poems read for LibriVox | The files, as a JSON array of URLs or workspace paths. |
| `whisper_model` | `ggml-large-v3-turbo-q5_0.bin` | Model file in `ggerganov/whisper.cpp`. |
| `language` | `auto` | Two-letter language code, or `auto` to detect it. |

## Output

`transcripts.parquet` on the workspace, with each file's `source`, `text` and
`srt`, and every transcript format in `transcripts/`.

## Licenses of the defaults

- Model: [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp), MIT.
- Recordings: from [LibriVox Short Poetry Collection 140](https://archive.org/details/spc140_1502_librivox), public domain.
