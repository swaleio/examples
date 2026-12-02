# Convert PDFs to a Markdown dataset

Turns a list of PDFs into a text dataset. Each PDF is fetched and converted to
Markdown by Docling in its own pair of tasks, and all the pairs run at the same
time; a last step gathers the Markdown files into one Parquet file with each
document's source URL.

| Step | Task definition | Compute |
|------|-----------------|---------|
| For each PDF: fetch it | `swaleio/http-request` | `cpu-4` |
| For each PDF: convert it to Markdown, pictures marked by placeholders | `swaleio/docling` | `cpu-4` |
| Gather the Markdown into `documents.parquet` | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. Docling converts a 10-page paper in under a minute
on a CPU compute type; give the convert task a GPU compute type for long
documents.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `pdf_urls` | three papers from arXiv | The PDFs, as a JSON array of URLs. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the dataset to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

`documents.parquet` on the workspace, with `url`, `markdown` and `characters`
for each PDF, and the Markdown files in `markdown/`.

## Licenses of the defaults

The three default PDFs are licensed CC BY 4.0 by their authors:
[Docling Technical Report](https://arxiv.org/abs/2408.09869),
[Docling: An Efficient Open-Source Toolkit for AI-driven Document Conversion](https://arxiv.org/abs/2501.17887)
and [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
A dataset made from them keeps their attribution.
