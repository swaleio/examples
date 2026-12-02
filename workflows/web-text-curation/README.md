# Curate web text with datatrove

Cleans web text the way pre-training datasets such as FineWeb are built, with
Hugging Face's datatrove: quality rules drop pages of boilerplate, lists and
spam, then MinHash finds and drops pages that are near-copies of each other.
Each datatrove stage runs as its own task, so the run's graph shows the
pipeline, and a last step counts what each stage kept and dropped.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Install the packages once, onto the workspace | `swaleio/python-3-13` | `cpu-4` |
| Read the documents | `swaleio/duckdb` | `cpu-4` |
| Apply Gopher's repetition and quality rules and C4's line rules ([`pipeline.py`](pipeline.py) `filter`) | `swaleio/python-3-13` | `cpu-4` |
| Compute MinHash signatures (`signatures`) | `swaleio/python-3-13` | `cpu-4` |
| Find signatures sharing a bucket (`buckets`) | `swaleio/python-3-13` | `cpu-4` |
| Group them into clusters of near-duplicates (`clusters`) | `swaleio/python-3-13` | `cpu-4` |
| Keep one document per cluster (`dedup`) | `swaleio/python-3-13` | `cpu-4` |
| Count each outcome, write `curated.parquet` | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every stage is its own task. Dropped documents are kept apart with the rule that
dropped them, under `curation/removed/`.

**Installed once:** the install step puts the packages in `packages/` on the
workspace, which every task of the run mounts, and the five stages import them
from there instead of each installing its own copy.

**Left out:** a language filter. datatrove's language identification downloads
either fastText's model (CC BY-SA 3.0) or a model under a non-commercial
license, and FineWeb is already English, so this pipeline has none. Add one
for multilingual input once you have checked its model's license.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `data` | one shard of `HuggingFaceFW/fineweb`'s 10BT sample | Parquet file or glob with `id` and `text`, as a DuckDB path. |
| `documents` | `20000` | Documents to curate. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the curated text to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

`curated.parquet` on the workspace, and every stage's files under `curation/`.

## Licenses

- Dataset: [HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), ODC-By 1.0; Common Crawl's terms of use apply to its texts.
- Packages the install step installs: datatrove, NLTK, Tokenizers and PyArrow (Apache-2.0), spaCy (MIT), xxhash (BSD-2-Clause) and NumPy (BSD-3-Clause), with their dependencies under permissive licenses.
