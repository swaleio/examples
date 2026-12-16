# Fine-tune a speech model for one language

Takes a speech recognition model that already understands many languages and
makes it better at one of them. The run transcribes a set of held-out clips
before training, fine-tunes the model on other clips of that language,
transcribes the same held-out clips again, and compares the two by word error
rate, the share of words a transcript gets wrong.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Take the training and held-out clips | `swaleio/duckdb` | `cpu-4` |
| Transcribe the held-out clips as the model came ([`transcribe.py`](transcribe.py)) | `swaleio/transformers` | `a100-1` |
| Fine-tune ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Transcribe them again with the fine-tuned model | `swaleio/transformers` | `a100-1` |
| Count the mistakes in both ([`score.py`](score.py)) | `swaleio/python-3-13` | `cpu-4` |
| Compare the two, write Parquet | `swaleio/duckdb` | `cpu-4` |

**What stays one script:** training, which is a single `Trainer.train()` on one
GPU. The first transcription runs beside it, since it needs only the model as
it came.

**The clips are read without an audio library** ([`audio.py`](audio.py)): they
are WAV, so the script walks the file's chunks itself and hands the model plain
samples. Nothing beyond what the task's image already carries is installed.

**What the comparison means.** Word error rate is counted over the whole set,
the total edits divided by the total words, rather than as an average of each
clip's own rate, so long clips weigh as much as the words they hold. Both
transcripts are compared after the same tidying: case folded and punctuation
removed. The run also lists the clips that improved most and any that got
worse.

What moves the error rate on clips the model never saw is clips, not passes
over them: a couple of thousand clips seen twice teaches the language, while a
few hundred seen many times over fits those clips instead. Raise `train_clips`
and `steps` together to keep the passes over the data where they are.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `openai/whisper-small` | Speech recognition model on the Hugging Face Hub. |
| `dataset` | the Dutch train split of `google/fleurs` | Parquet file or glob of training clips, as a DuckDB path. |
| `eval_dataset` | the Dutch test split of `google/fleurs` | The held-out clips, which the model never trains on. |
| `language` | `dutch` | Language of the clips, as the model names it. |
| `audio_column`, `text_column` | `audio`, `transcription` | The columns holding the clips and what is said. |
| `train_clips` | `2000` | Clips to train on. |
| `eval_clips` | `350` | Held-out clips to measure on. |
| `steps` | `500` | Training steps. |
| `batch_size` | `8` | Clips per step. |
| `learning_rate` | `1e-5` | Learning rate. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the fine-tuned model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `fine-tuned/` on the workspace, and
`transcripts.parquet` with a row per held-out clip: what was said, what each
model heard, and how many word edits each transcript needed. The two error
rates and the clips that changed most are in the last step's log.

## Licenses of the defaults

- Model: [openai/whisper-small](https://huggingface.co/openai/whisper-small), Apache-2.0.
- Clips: [google/fleurs](https://huggingface.co/datasets/google/fleurs), CC BY 4.0.
