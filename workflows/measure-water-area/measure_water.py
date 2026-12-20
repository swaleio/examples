"""Measures the water in one satellite scene, over the area given, on a CPU.

Only the part of the scene the area covers is read, three bands of it, so the
task fetches a few megabytes rather than a whole scene. Water is marked where
green light comes back stronger than near-infrared, which water absorbs almost
entirely, and the scene's own classification band removes clouds and their
shadows before anything is counted.
"""

import argparse
import json

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

# The classification band's codes for no data, cloud shadow, clouds and thin cirrus.
UNUSABLE = (0, 3, 8, 9, 10)


def band(href, bounds, shape=None):
    with rasterio.open(href) as scene:
        area = transform_bounds("EPSG:4326", scene.crs, *bounds)
        window = from_bounds(*area, transform=scene.transform)
        values = scene.read(1, window=window, out_dtype="float32", out_shape=shape,
                            resampling=Resampling.nearest)
        return values, scene.res[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, help="JSON file describing the scene to measure")
    parser.add_argument("--bounds", required=True, help="west,south,east,north in degrees")
    parser.add_argument("--threshold", type=float, required=True, help="Water index above which a pixel is water")
    parser.add_argument("--map", required=True, help="PNG file the water map is written to")
    parser.add_argument("--output", required=True, help="JSONL file the measurement is written to")
    args = parser.parse_args()

    with open(args.scene) as file:
        scene = json.load(file)
    bounds = tuple(float(value) for value in args.bounds.split(","))

    green, metres = band(scene["green"], bounds)
    near_infrared, _ = band(scene["nir"], bounds)
    # The classification band is coarser, so it is read onto the other bands' grid.
    classification, _ = band(scene["scl"], bounds, shape=green.shape)

    unusable = np.isin(classification.astype("uint8"), UNUSABLE)
    index = (green - near_infrared) / np.clip(green + near_infrared, 1, None)
    water = (index > args.threshold) & ~unusable
    clear = float(1 - unusable.mean())
    area = float(water.sum()) * metres * metres / 1e6

    picture = np.zeros(green.shape + (3,), dtype="uint8")
    picture[..., 0] = picture[..., 1] = picture[..., 2] = np.clip(green / 12, 0, 255).astype("uint8")
    picture[water] = (40, 110, 240)
    picture[unusable] = (230, 230, 230)
    Image.fromarray(picture).save(args.map)

    with open(args.output, "w") as output:
        output.write(json.dumps({"month": scene["month"], "date": scene["date"], "scene": scene["id"],
                                 "cloud_percent": round(scene["cloud"], 1),
                                 "clear_percent": round(clear * 100, 1),
                                 "water_km2": round(area, 2),
                                 "pixels": int(green.size)}) + "\n")
    print(f"{scene['month']}: {area:.2f} km2 of water, {clear * 100:.1f}% of the view clear, "
          f"from {scene['id']}")


if __name__ == "__main__":
    main()
