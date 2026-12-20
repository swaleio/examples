# Measure a lake's water area month by month

Measures how much water an area holds through a year, from satellite scenes. A
first task searches the catalog for the year's scenes over one grid square,
keeps the clearest of each month and exports the list; each month is then
measured on its own task, which reads only the part of the scene the area
covers; and a last task puts the year in one table.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Install the packages once, onto the workspace | `swaleio/python-3-13` | `cpu-4` |
| Find the clearest scene of each month | `swaleio/python-3-13` | `cpu-4` |
| For each month: measure the water ([`measure_water.py`](measure_water.py)) | `swaleio/python-3-13` | `cpu-4` each |
| Report the year, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** a month's measurement, which reads its three bands
and counts the water in one pass.

**How water is told apart:** water absorbs near-infrared light almost entirely
while still reflecting green, so a pixel counts as water where green comes back
stronger than near-infrared. The scene's own classification band marks clouds,
their shadows and missing data, and those pixels are left out before anything
is counted, with the share that stayed usable reported beside each month.

**Only the area is read.** The scenes are hosted as cloud-optimized GeoTIFFs,
so each task reads the window its area covers rather than the whole scene, a
few megabytes instead of hundreds. Every month uses the same grid square, so
the months are comparable.

The whole job runs on CPUs.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `bounds` | the western basins of Lake Mead | The area, as `west,south,east,north` in degrees; it has to sit inside one scene. |
| `year` | `2026` | Year to measure. |
| `tile` | `MGRS-11SPV` | Grid square every month comes from. |
| `max_cloud` | `20` | Highest cloud cover a scene may report to be considered. |
| `threshold` | `0.0` | Water index above which a pixel counts as water. |
| `catalog_url` | Earth Search | STAC search endpoint. |
| `collection` | `sentinel-2-l2a` | Collection to search. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the measurements to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

On the workspace: `water-area.parquet` with one row per month, its scene, date,
water area and how much of the view was clear, and a map per month in `maps/`
with the water in blue and the pixels that were left out in white. The year's
table and its range are in the report step's log.

## Licenses of the defaults

- Scenes: Sentinel-2 L2A from the [Sentinel-2 Cloud-Optimized GeoTIFFs](https://registry.opendata.aws/sentinel-2-l2a-cogs/) on AWS, free and open under the [Copernicus Sentinel data terms](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice). Anything made from them says "Contains modified Copernicus Sentinel data" and the year.
- Packages the install step installs: rasterio (BSD-3-Clause), with its own GDAL (MIT), NumPy (BSD-3-Clause) and Pillow (MIT-CMU).
