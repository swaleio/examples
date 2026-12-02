# OCR pages with a vision-language model

Transcribes a PDF page by page with a vision-language model: each page is
rendered to an image, the model writes out the page as Markdown, and the pages
are joined into one document. This suits scans and layouts a text extractor
cannot read. For born-digital PDFs, `swaleio/docling` is faster and keeps the
document's structure; see the [PDFs to Markdown](../pdfs-to-markdown) workflow.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Fetch the PDF | `swaleio/http-request` | `cpu-4` |
| Render each page to PNG | `swaleio/python-3-13` | `cpu-4` |
| Write one request per page, with the page inline | `swaleio/duckdb` | `cpu-4` |
| Transcribe | `swaleio/vllm-batch` | `a100-1` |
| Join the pages into one Markdown document | `swaleio/duckdb` | `cpu-4` |

Every step is its own task; only transcription holds a GPU.

The last step prints each page's `finish_reason`. `length` means the page ran
into the token limit. With the default 2B model that happens on dense pages,
such as a list of references, where the model starts repeating itself. A larger
model, such as `Qwen/Qwen3-VL-8B-Instruct`, reads those pages better.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `pdf_url` | the Docling technical report on arXiv | URL of the PDF. |
| `model` | `Qwen/Qwen3-VL-2B-Instruct` | Vision-language model on the Hugging Face Hub that vLLM serves. |
| `dpi` | `110` | Resolution the pages are rendered at. |

The download reads the secret `hf_token`.

## Output

`document.md` on the workspace, with the pages separated by `---`, and
`pages.parquet` with each page's Markdown and `finish_reason`.

## Licenses of the defaults

- Model: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), Apache-2.0.
- Document: [Docling Technical Report](https://arxiv.org/abs/2408.09869), CC BY 4.0.
- Packages the render step installs: pypdfium2 (Apache-2.0 or BSD-3-Clause; PDFium is BSD-3-Clause) and Pillow (MIT-CMU).
