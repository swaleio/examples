# Extract text from scanned images with Tesseract

Reads the text of scanned pages with Tesseract OCR. Each scan is fetched and
read in its own tasks, all at the same time: once as plain text, and once as a
table of words with Tesseract's confidence in each. A last step gathers the
text and each scan's mean word confidence into one Parquet file, so the scans
Tesseract struggled with stand out.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Make the output folders | `swaleio/bash` | `cpu-4` |
| For each scan: fetch it | `swaleio/http-request` | `cpu-4` |
| For each scan: read its text, and its words with confidences, in parallel | `swaleio/tesseract` | `cpu-4` each |
| Gather text and confidences into `scans.parquet` | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `image_urls` | two sample scans from Tesseract's test data | The scans, as a JSON array of URLs. |
| `language` | `eng+deu+fra` | Tesseract language codes, joined with `+`. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the dataset to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

`scans.parquet` on the workspace, with `url`, `text` and
`mean_word_confidence` (0 to 100) for each scan, and Tesseract's `.txt` and
`.tsv` files in `text/`.

## Licenses of the defaults

- Scans: from [tesseract-ocr/test](https://github.com/tesseract-ocr/test), Apache-2.0.
