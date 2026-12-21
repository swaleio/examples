# Find and measure cells in microscopy images

Turns a folder of microscopy images into a table with one row per cell. A
segmentation model marks every nucleus in an image, and scikit-image measures
each one: how large it is, where it sits, how bright it is and how round. The
images are split into shards that run at the same time, and a few of them come
back with the outlines drawn on, to check the result by eye.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Install the packages once, onto the workspace | `swaleio/python-3-13` | `cpu-4` |
| Fetch the model once, onto the workspace | `swaleio/python-3-13` | `cpu-4` |
| Fetch the images | `swaleio/http-request` | `cpu-4` |
| Unpack the images | `swaleio/python-3-13` | `cpu-4` |
| For each shard: find and measure its cells ([`segment_cells.py`](segment_cells.py)) | `swaleio/python-3-13` | `cpu-4` each |
| Summarize the cells, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** a shard's segmentation, which loads the model once
and uses it for every image it was given.

**Fetched once, used by all:** the packages and the model weights both land on
the workspace, which every task of the run mounts, so the shards share one copy
instead of fetching their own. Adding shards adds no downloads.

**The measurements** are the ones a biologist would ask for first: the area in
pixels, the centre, the mean brightness, and two shape numbers: roundness, the
short axis over the long one, which is 1 for a circle, and solidity, how much of
the outline's own hull the cell fills. A nucleus split in two by the model shows up as two small, round cells,
which is why the summary gives the spread of areas and not just the average.

The model runs on a CPU here. Raise `compute_type` on the shard task to put it
on a GPU, which it uses if there is one.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `fluorescence_nuclei_and_cells` | InstanSeg model that marks the cells. |
| `images_url` | BBBC039, a set of fluorescence microscopy images | URL of a ZIP file of images. |
| `pattern` | `*.tif` | Which files in the archive to read. |
| `limit` | `40` | Images to read, in name order; zero reads them all. |
| `shards` | `["0", "1", "2", "3"]` | One segmentation task per element. |
| `overlays_per_shard` | `2` | Images each shard draws the outlines on. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the measurements to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

On the workspace: `cells.parquet` with a row per cell, and the drawn images in
`overlays/`. The counts, the spread of cell sizes and the busiest images are in
the summary step's log.

## Licenses of the defaults

- Model: [InstanSeg](https://github.com/instanseg/instanseg), Apache-2.0, weights included.
- Images: [BBBC039](https://bbbc.broadinstitute.org/BBBC039) from the Broad Bioimage Benchmark Collection, CC0.
- Packages the install step installs: InstanSeg and PyTorch (Apache-2.0 and BSD-3-Clause), with scikit-image and NumPy (BSD-3-Clause) and Pillow (MIT-CMU).
