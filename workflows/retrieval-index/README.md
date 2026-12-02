# Build a retrieval index

Builds the index a retrieval-augmented generation (RAG) application searches.
Each PDF is fetched and split into chunks of text by Docling, all PDFs at the
same time; Text Embeddings Inference embeds every chunk; DuckDB stores chunks
and vectors in one Parquet file; and a test query is answered from it with
cosine similarity, to show the index works.

| Step | Task definition | Compute |
|------|-----------------|---------|
| For each PDF: fetch it | `swaleio/http-request` | `cpu-4` |
| For each PDF: convert it to chunks | `swaleio/docling` | `cpu-4` |
| Serve the embedding model, as a runner | `swaleio/tei-serve` | `a100-1` |
| Wait for the server, checking every 5 seconds | `swaleio/http-request` | `cpu-4` |
| Embed the chunks, 32 per request | `swaleio/python-3-13` | `cpu-4` |
| Embed the test query | `swaleio/http-request` | `cpu-4` |
| Write `index.parquet`, count chunks per document | `swaleio/duckdb` | `cpu-4` |
| Find the five chunks closest to the query | `swaleio/duckdb` | `cpu-4` |
| Upload the index, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task. The embedding client is a short Python script inside
the workflow that uses only the standard library. Docling counts each chunk's
tokens with a tokenizer it downloads from the Hugging Face Hub.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `pdf_urls` | three papers from arXiv | The PDFs, as a JSON array of URLs. |
| `model` | `BAAI/bge-small-en-v1.5` | Embedding model; the query must be embedded with the same one. |
| `query` | a question about Docling's tables | A question to test the index with; leave double quotes out of it. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the index to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

`index.parquet` on the workspace, with `url`, `chunk`, `text` and `embedding`
for every chunk. The five closest chunks to the query are in the search task's
log.

## Licenses of the defaults

- Embedding model: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT.
- Chunking tokenizer: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0.
- Documents: three arXiv papers licensed CC BY 4.0 by their authors, listed in the [PDFs to Markdown](../pdfs-to-markdown) workflow. An index of them keeps their attribution.
