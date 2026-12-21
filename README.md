# Swale example workflows

Ready-to-run [Swale](https://swale.io) workflows for the jobs machine-learning
teams run over and over: batch inference and labeling with an LLM, building
datasets from documents, images and audio, fine-tuning and aligning models,
evaluating, merging, quantizing and serving them. Each workflow is a YAML file
built from the task definitions published by `swaleio` on Swale Hub, and splits
its job into separate tasks, so a run's graph shows each step, its logs and its
outputs, and only the steps that need a GPU hold one.

Some workflows also run short Python scripts kept next to them in this
repository. Those workflows clone this repository at the branch, tag or full
commit SHA their `examples_ref` input names, `main` by default; pin a commit's
full SHA to keep a workflow's scripts fixed.

Each task names the task definition release it was checked with, as
`swaleio/<name>@<version>`. A workflow you add keeps those releases until you
update it from a newer copy of its file with `swale workflow update --file`.

## Running a workflow

1. Clone this repository, or download a workflow's `workflow.yaml`, and add it
   to a project with the CLI or with **Add Workflow → Upload File** in the app:

   ```sh
   swale workflow create --project-name my-project --file workflows/generate-responses/workflow.yaml
   ```

   **Import from GitHub** reads only repositories on GitHub accounts that the
   Swale GitHub App is installed on and that your GitHub user can access, so it
   cannot read this repository. To import a workflow from GitHub instead, fork
   this repository to such an account and import it from your fork.

2. Workflows that download gated models or upload to the Hugging Face Hub read
   a secret named `hf_token`; uploading needs a token with write access. Every
   upload step runs only when its `hub_repo` input is set.

3. Start a run, overriding any input:

   ```sh
   swale workflow run start --project-name my-project --workflow-id <id> --input limit=50
   ```

The [Swale documentation](https://docs.swale.io) covers workflows, task
definitions and compute types.

## Layout

```
workflows/<name>/workflow.yaml      the workflow
workflows/<name>/README.md          what it does, its steps, inputs, outputs and licenses
workflows/<name>/*.py               the scripts it runs, if any
workflows/<name>/requirements*.txt  the pinned packages its scripts install, if any
tools/check_workflows.py            the check CI runs on every workflow
```

A workflow runs only what is in its own folder.

## Workflows

### Inference, labeling and evaluation with LLMs

| Workflow | What it does | GPU steps |
|----------|--------------|-----------|
| [generate-responses](workflows/generate-responses) | Answers every prompt in a dataset with a chat model, as Parquet | vLLM batch |
| [label-text](workflows/label-text) | Labels texts with one of a fixed set of labels and measures agreement | vLLM batch |
| [classify-images](workflows/classify-images) | Labels images with a vision-language model and measures agreement | vLLM batch |
| [detect-objects](workflows/detect-objects) | Finds objects as bounding boxes with a vision-language model | vLLM batch |
| [track-objects-in-video](workflows/track-objects-in-video) | Follows the objects you name through a video and draws their masks | transformers |
| [caption-video](workflows/caption-video) | Captions a video frame by frame and summarizes it | vLLM batch |
| [ocr-pages](workflows/ocr-pages) | Transcribes a PDF page by page with a vision-language model | vLLM batch |
| [compare-ocr-models](workflows/compare-ocr-models) | Has several OCR models read the same pages and scores them against a benchmark | vLLM batch, one per model |
| [synthetic-reasoning-data](workflows/synthetic-reasoning-data) | Builds a chain-of-thought dataset, judged against references | vLLM batch |
| [llm-as-a-judge](workflows/llm-as-a-judge) | Scores a model's answers from 1 to 10 with a judge model | vLLM batch |
| [best-of-n-answers](workflows/best-of-n-answers) | Samples several answers per question and keeps the best-scored one | vLLM batch, reward model |

### Datasets from documents, images, audio and text

| Workflow | What it does | GPU steps |
|----------|--------------|-----------|
| [pdfs-to-markdown](workflows/pdfs-to-markdown) | Converts PDFs to a Markdown dataset with Docling, one task per PDF | none |
| [scans-to-text](workflows/scans-to-text) | Reads scanned pages with Tesseract, one task per scan | none |
| [transcribe-audio](workflows/transcribe-audio) | Transcribes audio or video files with whisper.cpp, one task per file | whisper.cpp |
| [speech-dataset](workflows/speech-dataset) | Builds a speech-recognition dataset of transcribed clips | whisper.cpp |
| [fine-tune-speech-model](workflows/fine-tune-speech-model) | Fine-tunes a speech model for one language and measures the gain | training, transcription |
| [dataset-statistics](workflows/dataset-statistics) | Profiles, filters, deduplicates and re-packs a Parquet dataset | none |
| [embed-dataset](workflows/embed-dataset) | Embeds every row with Text Embeddings Inference and parallel clients | TEI |
| [retrieval-index](workflows/retrieval-index) | Builds a RAG index from PDFs and answers a test query | TEI |
| [semantic-deduplication](workflows/semantic-deduplication) | Drops rows that mean nearly the same | vLLM batch |
| [entity-extraction](workflows/entity-extraction) | Extracts named entities of types you name with GLiNER | none |
| [redact-personal-data](workflows/redact-personal-data) | Redacts personal details across many documents and measures what leaked | none |
| [web-text-curation](workflows/web-text-curation) | Filters and deduplicates web text with datatrove | none |
| [build-analytics-tables](workflows/build-analytics-tables) | Builds tested staging views and analytics tables with dbt on DuckDB | none |
| [compare-embedding-models](workflows/compare-embedding-models) | Measures which embedding model retrieves best on a labeled set | TEI, one per model |

### Training and aligning language models

| Workflow | What it does | GPU steps |
|----------|--------------|-----------|
| [fine-tune-evaluate-quantize](workflows/fine-tune-evaluate-quantize) | Fine-tunes, evaluates, converts to GGUF, quantizes and publishes | TRL SFT, lm-eval |
| [compare-fine-tunes](workflows/compare-fine-tunes) | Fine-tunes twice with different settings and compares scores | TRL SFT, lm-eval |
| [train-then-serve](workflows/train-then-serve) | Fine-tunes a model and serves it with vLLM in the same run | TRL SFT, vLLM |
| [dpo-alignment](workflows/dpo-alignment) | Aligns a model with DPO and measures its win rate with a judge | TRL DPO, vLLM batch |
| [kto-alignment](workflows/kto-alignment) | Aligns a model with KTO and measures its win rate with a judge | TRL KTO, vLLM batch |
| [reward-model](workflows/reward-model) | Trains a reward model and scores held-out preference pairs | TRL reward |
| [grpo-math](workflows/grpo-math) | Trains math reasoning with GRPO and a checked reward | TRL GRPO, lm-eval |
| [rloo-math](workflows/rloo-math) | Trains math reasoning with RLOO and a checked reward | TRL RLOO, lm-eval |
| [distill-model](workflows/distill-model) | Distills a larger model into a smaller one | TRL distillation, lm-eval |
| [fine-tune-vision-language-model](workflows/fine-tune-vision-language-model) | Fine-tunes a vision-language model and compares accuracy | TRL SFT, vLLM batch |

### Merging, quantizing and serving

| Workflow | What it does | GPU steps |
|----------|--------------|-----------|
| [merge-models](workflows/merge-models) | Merges two fine-tunes with mergekit and scores all three | lm-eval |
| [quantize-and-pick](workflows/quantize-and-pick) | Quantizes to several presets and keeps the smallest good one | llama.cpp |
| [score-gguf](workflows/score-gguf) | Scores a GGUF model's math answers on a CPU, with parallel clients | none by default |

### Training task-specific models with scripts

| Workflow | What it does | GPU steps |
|----------|--------------|-----------|
| [text-classification](workflows/text-classification) | Fine-tunes an encoder to classify text | training, prediction |
| [text-regression](workflows/text-regression) | Fine-tunes an encoder to predict a number per text | training, prediction |
| [token-classification](workflows/token-classification) | Fine-tunes an encoder to tag named entities | training, tagging |
| [extractive-question-answering](workflows/extractive-question-answering) | Fine-tunes a model to find answers in long documents | training, scoring tokens |
| [summarization](workflows/summarization) | Fine-tunes a sequence-to-sequence model to summarize | training, generation |
| [translation](workflows/translation) | Fine-tunes a translation model | training, generation |
| [sentence-embeddings](workflows/sentence-embeddings) | Fine-tunes a sentence-embedding model for retrieval | training, embedding |
| [setfit-classifier](workflows/setfit-classifier) | Trains a few-shot classifier with SetFit | training, prediction |
| [image-classification](workflows/image-classification) | Fine-tunes a vision transformer to classify images | training, prediction |
| [image-regression](workflows/image-regression) | Fine-tunes a vision transformer to predict a number per image | training, prediction |
| [object-detection](workflows/object-detection) | Fine-tunes an object detector and scores its mAP | training, detection |
| [tabular-gradient-boosting](workflows/tabular-gradient-boosting) | Trains gradient-boosted trees on a table | none |
| [forecast-page-views](workflows/forecast-page-views) | Forecasts daily page views and scores the forecast against a plain rule | none |
| [keep-the-best-model](workflows/keep-the-best-model) | Trains candidates and replaces the model saved in a repository only when one wins | none |

### Generating images, video and audio

| Workflow | What it does | GPU steps |
|----------|--------------|-----------|
| [generate-images](workflows/generate-images) | Generates several images per prompt and keeps the best by a judge's score | image generation, vLLM batch |
| [generate-video-clips](workflows/generate-video-clips) | Generates a clip per prompt and joins them into one video | video generation |
| [document-to-audio-episode](workflows/document-to-audio-episode) | Writes a document as a two-host conversation and voices it | vLLM batch, speech |

### Rendering and video

| Workflow | What it does | GPU steps |
|----------|--------------|-----------|
| [render-animation](workflows/render-animation) | Renders a Blender animation in parallel chunks and encodes it into a video | Blender |
| [package-video-for-streaming](workflows/package-video-for-streaming) | Encodes a video at several sizes as HLS and writes the master playlist | none |
| [video-clip-dataset](workflows/video-clip-dataset) | Cuts a video at its scene changes into a dataset you can search in words | vLLM batch, embedding |

### Science

| Workflow | What it does | GPU steps |
|----------|--------------|-----------|
| [fold-proteins](workflows/fold-proteins) | Predicts a structure for every protein in a FASTA file and ranks them | ESMFold |
| [measure-water-area](workflows/measure-water-area) | Measures a lake's water area month by month from satellite scenes | none |
| [segment-cells](workflows/segment-cells) | Finds every nucleus in microscopy images and measures each cell | none |

Each workflow's README lists its steps, says which part stays one script and
why, and gives the licenses of its default model, data and the packages its
scripts install.

## Feedback

Report a problem with an example, or ask for a new one, in
[swaleio/feedback](https://github.com/swaleio/feedback), and ask questions in
[Discussions](https://github.com/orgs/swaleio/discussions).

## Licenses

The workflows, scripts and tools in this repository are licensed under the
[MIT License](LICENSE). The models, datasets, documents and packages they use
keep their own licenses, listed in each workflow's README. Defaults are chosen
under licenses that allow commercial use; check the license of anything you put
in their place.
