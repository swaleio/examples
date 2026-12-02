# Build a speech dataset

Turns long recordings into a speech-recognition dataset of short clips, each
with its transcription. whisper.cpp transcribes every recording into segments
with start and end times; FFmpeg cuts one clip per segment; and DuckDB packages
the clips and their text as Parquet, with the audio in the shape of a Hugging
Face `Audio` column, ready for training or for the Hugging Face Hub.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the whisper.cpp model | `swaleio/hf-download` | `cpu-4` |
| For each recording: convert it to 16 kHz mono WAV | `swaleio/ffmpeg` | `cpu-4` |
| For each recording: transcribe it into timed segments | `swaleio/whisper-cpp` | `a100-1` |
| List the segments, keep those within the length range | `swaleio/duckdb` | `cpu-4` |
| Cut one clip per kept segment | `swaleio/ffmpeg` | `cpu-4` |
| Package clips and text into `speech.parquet` | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `media_urls` | three poems read for LibriVox | The recordings, as a JSON array of URLs or workspace paths. |
| `whisper_model` | `ggml-large-v3-turbo-q5_0.bin` | Model file in `ggerganov/whisper.cpp`. |
| `language` | `en` | Two-letter language code, or `auto`. |
| `min_seconds` | `1` | Shortest clip kept. |
| `max_seconds` | `30` | Longest clip kept. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the dataset to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

`speech.parquet` on the workspace, with `audio` (`bytes` and `path`),
`transcription` and `seconds` for each clip.

The transcriptions come from a model, not from people. Check a sample before
training on them.

## Licenses of the defaults

- Model: [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp), MIT.
- Recordings: from [LibriVox Short Poetry Collection 140](https://archive.org/details/spc140_1502_librivox), public domain.
