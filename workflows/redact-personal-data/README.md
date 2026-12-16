# Redact personal data and count what leaked

Replaces the personal details in a pile of documents with labels saying what
kind of detail each was, so the text still reads, and then measures the job:
every document in the set comes with a list of the details it holds, so the run
looks for each of those values in the redacted copy. Anything still there is a
leak, and the last step reports the leak rate per kind of detail.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Install the packages once, onto the workspace | `swaleio/python-3-13` | `cpu-4` |
| Prepare the documents | `swaleio/duckdb` | `cpu-4` |
| For each shard: redact and check ([`redact.py`](redact.py)) | `swaleio/python-3-13` | `cpu-4` each |
| Report what leaked, write Parquet | `swaleio/duckdb` | `cpu-4` |

**The redaction never sees the answers.** The analyzer reads the text and
nothing else. The list of values is opened afterwards, by the check, which is
what makes the leak rate worth reading.

**Why measure at all.** A redactor's own confidence score says how sure it was
about what it found, not what it walked past. The leak rate is the other half,
and it splits by kind: on the default set, the general kinds come out clean,
while the identifiers an organization invents for itself leak most. Those are
the kinds worth a pattern of your own, which the analyzer takes as a custom
recognizer.

**Shards.** The documents are split by row, one task each, and every task
imports the packages the first step put on the workspace rather than installing
its own copy. More shards is more parallel work for the same money.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `documents` | a set of synthetic documents | Parquet file or glob of the documents, as a DuckDB path. |
| `text_column`, `entities_column` | `text`, `entities` | The document, and the details it holds. |
| `limit` | `400` | Documents to read. |
| `shards` | `["0", "1", "2", "3"]` | One CPU task runs per element. |
| `score_threshold` | `0.4` | How sure the analyzer must be to redact something; lower redacts more and reads worse. |
| `language` | `en` | Language the documents are in. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |

## Output

On the workspace: the redacted documents in `redacted/`, one JSONL per shard,
and `checks.parquet` with a row per detail saying what kind it was and whether
it survived. The leak rate overall and per kind is in the last step's log.

## Licenses of the defaults

- Documents: [gretelai/gretel-pii-masking-en-v1](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1), Apache-2.0. They are synthetic, so no real person's details are being passed around.
- Packages the steps install: [Presidio](https://github.com/microsoft/presidio), MIT, and spaCy's `en_core_web_lg`, MIT.
