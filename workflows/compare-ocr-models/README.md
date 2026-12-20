# Compare OCR models on a benchmark

Has several models read the same pages and scores them against checks someone
wrote for those pages, rather than against another model's opinion. Each model
is fetched and run on its own GPU at the same time, each writes its reading of
every page, and a last step runs the benchmark's own scorer over all of them
and prints the table it produces.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the benchmark's pages and checks | `swaleio/hf-download` | `cpu-4` |
| Render the pages the checks refer to ([`render_pages.py`](render_pages.py)) | `swaleio/python-3-13` | `cpu-4` |
| For each model: fetch it | `swaleio/hf-download` | `cpu-4` each |
| For each model: write one request per page | `swaleio/duckdb` | `cpu-4` each |
| For each model: read the pages | `swaleio/vllm-batch` | `a100-1` each |
| For each model: write its readings out ([`write_markdown.py`](write_markdown.py)) | `swaleio/python-3-13` | `cpu-4` each |
| Score every model against the checks | `swaleio/python-3-13` | `cpu-4` |

**What the checks are.** Each one names a page and something that must be true
of a correct reading of it: a phrase that has to appear, a phrase that must not,
or two phrases that have to appear in that order. They were written by people
for these pages, so a model is measured against the page rather than against
another model.

**Every model reads the same images.** The pages are rendered once, before any
model runs, so the comparison cannot turn on one model having been given a
sharper picture. Only the pages the chosen checks refer to are rendered, and
when `pages` limits them, whole PDFs are taken until there are that many and
only their checks are scored.

**Each model's files are numbered** by its place in the list: its weights in
`models/<n>`, its requests and its readings beside them, so models that run at
the same time never collide. The scorer then finds one folder of readings per
model.

Adding a model is one entry in `models`. The models in the default list all run
on the engine's own settings; a model that needs a flag can be given one through
the `swaleio/vllm-batch` task's `flags` input.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `models` | three small OCR models | Models to compare, as a JSON array of Hugging Face repo ids. |
| `benchmark` | `allenai/olmOCR-bench` | Dataset holding the pages and the checks. |
| `tests` | `["old_scans.jsonl"]` | Which check files to score against. |
| `benchmark_files` | that file and its pages | Files of the dataset to download, as comma-separated globs. |
| `pages` | `40` | Pages to read, taking whole PDFs; zero reads every page the checks refer to. |
| `dpi` | `150` | Resolution the pages are rendered at. |
| `instruction` | a line asking for the page as Markdown | What each model is asked to do with a page. |
| `max_tokens` | `2048` | Longest reading of one page. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |

The downloads read the secret `hf_token`.

## Output

Every model's reading of every page as Markdown, in the `scoring` directory on
the workspace beside the checks it was scored against, one folder per model.
The scorer's table, with each model's overall score, its score per kind of
check and a confidence interval, is in the last step's log.

## Licenses of the defaults

- Models: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and [lightonai/LightOnOCR-2-1B](https://huggingface.co/lightonai/LightOnOCR-2-1B), Apache-2.0, and [zai-org/GLM-OCR](https://huggingface.co/zai-org/GLM-OCR), MIT.
- Benchmark: [allenai/olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench), ODC-BY.
- Packages the steps install: olmocr and pypdfium2 (Apache-2.0 and BSD-3-Clause), with NumPy (BSD-3-Clause) and Pillow (MIT-CMU).
