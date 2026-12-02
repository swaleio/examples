# Extract named entities with GLiNER

Finds named entities of the types you name, such as people, organizations,
places and dates, in a collection of texts, with GLiNER. GLiNER takes the types
as plain words when it runs, so there is nothing to train. The texts are split
into shards that several CPU tasks read at the same time, and SQL gathers what
they found.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Install the packages once, onto the workspace | `swaleio/python-3-13` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Number the texts and cut each to `max_characters` | `swaleio/duckdb` | `cpu-4` |
| For each shard: extract the entities ([`extract.py`](extract.py)) | `swaleio/python-3-13` | `cpu-4` each |
| Count mentions per type and list the most frequent entities | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the extraction pass over a shard, one model call per
text.

**Why it runs on CPUs:** GLiNER 0.2.30, its latest release, accepts only
Transformers below 5.23, while the GPU image runs 5.24. So this workflow
installs its own copy of the stack, with the CPU build of PyTorch. A small
GLiNER model reads a few texts a second on `cpu-4`; add shards to go faster.
Once GLiNER accepts current Transformers, the extraction can move to the
`transformers` task on a GPU.

**Installed once:** the install step puts the packages in `packages/` on the
workspace, which every task of the run mounts, and each extraction task imports
them from there instead of installing its own copy. Adding shards adds no
installs.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `urchade/gliner_small-v2.1` | GLiNER model on the Hugging Face Hub. |
| `texts` | the test split of `abisee/cnn_dailymail` 3.0.0 | Parquet file or glob, as a DuckDB path. |
| `text_column` | `article` | Column holding each text. |
| `limit` | `200` | Texts to read. |
| `max_characters` | `1500` | Characters of each text that are read. |
| `labels` | `person,organization,location,date` | Entity types, as plain words. |
| `shards` | `["0", "1", "2", "3"]` | One extraction task per element. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the entities to, as `data/train.parquet`. |

The download and the upload read the secret `hf_token`.

## Output

`entities.parquet` on the workspace, one row per entity with the text it was
found in, its words, type, score and character offsets.

## Licenses

- Model: [urchade/gliner_small-v2.1](https://huggingface.co/urchade/gliner_small-v2.1), Apache-2.0; it loads the tokenizer of [microsoft/deberta-v3-small](https://huggingface.co/microsoft/deberta-v3-small), MIT, from the Hugging Face Hub.
- Dataset: [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail), Apache-2.0.
- Packages the install step installs: GLiNER, Transformers and PyArrow (Apache-2.0), PyTorch (BSD-3-Clause), protobuf (BSD-3-Clause), with their dependencies under permissive licenses.
