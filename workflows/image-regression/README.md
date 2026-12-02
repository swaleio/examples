# Fine-tune a vision transformer for image regression

Fine-tunes a vision transformer to predict a number for each image. The default
target is the number of objects annotated in each picture of a construction-site
dataset, a simple way to count without drawing boxes; set `target` to any SQL
expression over the dataset's columns to predict something else.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Prepare the splits and compute the target, print its range | `swaleio/duckdb` | `cpu-4` |
| Decode, check, resize and normalize every image ([`preprocess.py`](../image-classification/preprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train with one output and a mean-squared-error loss ([`train.py`](../image-classification/train.py) `--regression`) | `swaleio/transformers` | `a100-1` |
| Predict the eval split ([`predict.py`](../image-classification/predict.py)) | `swaleio/transformers` | `a100-1` |
| Compute mean absolute error, root mean squared error, correlation and exact counts | `swaleio/duckdb` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

The scripts are the [image classification](../image-classification)
workflow's, run with `--regression`.

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `google/vit-base-patch16-224-in21k` | Image model to fine-tune. |
| `train_data`, `eval_data` | the train and validation splits of `keremberke/construction-safety-object-detection` | Parquet files or globs with a Hugging Face Image column, as DuckDB paths. |
| `image_column` | `image` | The Image column. |
| `target` | `len(objects.category)` | SQL expression giving the number to predict. |
| `epochs` | `10` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, the predictions in
`predictions.parquet`, and the error measures in `metrics.json`.

## Licenses

- Model: [google/vit-base-patch16-224-in21k](https://huggingface.co/google/vit-base-patch16-224-in21k), Apache-2.0.
- Dataset: [keremberke/construction-safety-object-detection](https://huggingface.co/datasets/keremberke/construction-safety-object-detection), CC BY 4.0.
- Packages the image step installs: NumPy (BSD-3-Clause), Pillow (MIT-CMU) and PyArrow (Apache-2.0).
