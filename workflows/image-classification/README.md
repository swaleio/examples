# Fine-tune a vision transformer for image classification

Fine-tunes a vision transformer to put images into classes, here bean leaves
into healthy, angular leaf spot and bean rust, and measures it on held-out
images. Checking, resizing and normalizing the images runs on a CPU, so the
GPU is held only for training and prediction.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Prepare the splits, count each label | `swaleio/duckdb` | `cpu-4` |
| Decode, check, resize and normalize every image ([`preprocess.py`](preprocess.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Predict the eval split ([`predict.py`](predict.py)) | `swaleio/transformers` | `a100-1` |
| Compute accuracy, per-class F1 and macro F1 | `swaleio/duckdb` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU.

The [classify images](../classify-images) workflow asks a vision-language
model the same question without training it; compare the two.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `google/vit-base-patch16-224-in21k` | Image model to fine-tune. |
| `train_data`, `eval_data` | the train and validation splits of `AI-Lab-Makerere/beans` | Parquet files or globs with a Hugging Face Image column, as DuckDB paths. |
| `image_column`, `label_column` | `image`, `labels` | The Image column and the label number column. |
| `labels` | `angular_leaf_spot,bean_rust,healthy` | Label names in label-number order. |
| `epochs` | `5` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, the predictions in
`predictions.parquet`, and `metrics.json` with accuracy and macro F1.

## Licenses

- Model: [google/vit-base-patch16-224-in21k](https://huggingface.co/google/vit-base-patch16-224-in21k), Apache-2.0.
- Dataset: [AI-Lab-Makerere/beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans), MIT.
- Packages the image step installs: NumPy (BSD-3-Clause), Pillow (MIT-CMU) and PyArrow (Apache-2.0).
