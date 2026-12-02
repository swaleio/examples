# Fine-tune an object detection model

Fine-tunes an object detector, RT-DETRv2, to find and box chosen kinds of
objects, here safety equipment and machinery on construction sites. The
annotations are checked and converted to COCO format on a CPU; the detector
trains and detects on a GPU; and the detections are scored with COCO mean
average precision, and drawn on sample images, on a CPU.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Prepare the splits, count boxes per category | `swaleio/duckdb` | `cpu-4` |
| Drop boxes with no area or outside their image, write COCO annotations ([`check_annotations.py`](check_annotations.py)) | `swaleio/python-3-13` | `cpu-4` |
| Train ([`train.py`](train.py)) | `swaleio/transformers` | `a100-1` |
| Detect in the eval images ([`predict.py`](predict.py)) | `swaleio/transformers` | `a100-1` |
| Score mean average precision ([`score.py`](score.py)), and draw sample detections ([`draw.py`](draw.py)) | `swaleio/python-3-13` | `cpu-4` each |
| Upload the detector, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the training loop, which holds the model, the
optimizer and the batches together on one GPU. The image processor resizes
each image and turns its boxes into training targets inside it, on the fly.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `PekingU/rtdetr_v2_r18vd` | Object detector to fine-tune. |
| `train_data`, `eval_data` | the train and validation splits of `keremberke/construction-safety-object-detection` | Parquet files or globs with `image_id`, `image` and `objects` (`bbox` as x, y, width, height, and `category`), as DuckDB paths. |
| `categories` | the dataset's 17 categories | Category names in category-number order. |
| `epochs` | `30` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the detector to. |

The download and the upload read the secret `hf_token`.

## Output

The fine-tuned detector in `model/` on the workspace, the detections in
`detections.json`, the scores in `metrics.json`, and drawn samples in
`samples/`.

## Licenses

- Model: [PekingU/rtdetr_v2_r18vd](https://huggingface.co/PekingU/rtdetr_v2_r18vd), Apache-2.0.
- Dataset: [keremberke/construction-safety-object-detection](https://huggingface.co/datasets/keremberke/construction-safety-object-detection), CC BY 4.0.
- Packages the CPU steps install: pycocotools (BSD-2-Clause), NumPy (BSD-3-Clause), PyArrow (Apache-2.0) and Pillow (MIT-CMU).
- Package the training step installs: SciPy (BSD-3-Clause).
