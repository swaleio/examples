# Profile, filter and re-pack a dataset

Looks at a Parquet dataset before it is used, then cleans and re-packs it, all
with DuckDB on a CPU. The first task profiles every column (type, distinct
values, minimum, maximum, average, quartiles, nulls) and the length of the
text column; the second drops exact duplicates of the text and rows outside a
length range, and writes the rest as evenly sized Parquet files.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Profile the columns and the text lengths | `swaleio/duckdb` | `cpu-4` |
| Drop duplicates and outliers, re-pack into Parquet files | `swaleio/duckdb` | `cpu-4` |
| Upload the files, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `dataset` | the `train_sft` split of `HuggingFaceH4/ultrafeedback_binarized` | Parquet file or glob, as a DuckDB path. |
| `text_column` | `prompt` | Column deduplicated and filtered on. |
| `min_chars` | `20` | Shortest text kept. |
| `max_chars` | `4000` | Longest text kept. |
| `rows_per_file` | `20000` | Rows per output file, roughly. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the files to, under `data/`. |

The upload reads the secret `hf_token`. For datasets of tens of gigabytes, give
the tasks `cpu-16`.

## Output

`packed/train-0.parquet`, `packed/train-1.parquet` and so on, on the
workspace. The profile is in the first task's log.

## Licenses of the defaults

- Dataset: [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized), MIT.
