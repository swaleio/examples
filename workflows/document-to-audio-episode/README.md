# Turn a document into a two-voice audio episode

Reads a document and gives it back as a conversation between two hosts. Docling
converts the document to Markdown, a chat model writes the script as turns held
to a JSON shape, a dialogue model voices the turns a few at a time on separate
GPUs, and FFmpeg joins the parts into one MP3.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the writer, and the dialogue model, in parallel | `swaleio/hf-download` | `cpu-4` |
| Fetch the document | `swaleio/http-request` | `cpu-4` |
| Convert it to Markdown | `swaleio/docling` | `cpu-4` |
| Write the request, with the document inside it | `swaleio/duckdb` | `cpu-4` |
| Write the script | `swaleio/vllm-batch` | `a100-1` |
| Split the script into parts and print it | `swaleio/python-3-13` | `cpu-4` |
| For each part: voice its lines ([`speak.py`](speak.py)) | `swaleio/transformers` | `a100-1` each |
| Join the parts into one episode | `swaleio/ffmpeg` | `cpu-4` |

**What stays one script:** voicing a part, which holds the dialogue model on one
GPU for the whole exchange.

The script is held to a JSON shape by vLLM's structured outputs, so each turn
comes back with a speaker and a line and the split step needs no parsing rules.
The number of parts follows from the script's length: the split step exports the
list, and the run creates one voicing task per part.

**Voices can shift between parts.** The dialogue model is given no voice to
copy, so each part is a fresh reading; each one is seeded, so a rerun repeats
it, but two parts are not guaranteed to sound like the same two people. Fewer,
longer parts keep a voice steadier, within what the model can generate at once:
about 3,000 tokens of audio, or twelve seconds.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `document_url` | the Self-RAG paper on arXiv | URL of the document; anything Docling converts. |
| `writer` | `Qwen/Qwen3-8B` | Chat model that writes the script. |
| `voice_model` | `nari-labs/Dia-1.6B-0626` | Dialogue model that speaks it. |
| `voice_files` | the JSON and safetensors files | Files of the dialogue model to download, as comma-separated glob patterns. |
| `max_characters` | `12000` | Characters of the document the writer reads. |
| `turns` | `12` | Turns to ask for, counting each host's line as one. |
| `turns_per_part` | `2` | Turns voiced together. |
| `audio_tokens` | `2048` | Longest audio per part, in tokens; about 256 tokens is a second. |
| `seed` | `0` | Seed of the first part; each later part adds its position. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |

The downloads read the secret `hf_token`.

## Output

On the workspace: the document as Markdown in `markdown/`, each part's lines in
`parts/` and its audio in `audio/`, and the finished `episode/episode.mp3`. The
whole script is also printed in the split step's log.

## Licenses of the defaults

- Writer: [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), Apache-2.0.
- Dialogue model: [nari-labs/Dia-1.6B-0626](https://huggingface.co/nari-labs/Dia-1.6B-0626), Apache-2.0.
- Document: [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511), CC BY 4.0.
