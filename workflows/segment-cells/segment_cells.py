"""Finds the cells in one shard of microscopy images and measures each one, on a CPU.

The model marks every nucleus and every cell with its own label, and
scikit-image turns those labels into a row per cell: how large it is, where it
sits and how bright it is. The model is loaded once and used for every image of
the shard, which is the one step of the workflow that stays a single script.
"""

import argparse
import glob
import json
import os

import numpy as np
from instanseg import InstanSeg
from PIL import Image
from skimage.measure import regionprops_table


def outline(labels):
    """Marks the pixels where one label meets another, for the overlay."""
    edges = np.zeros(labels.shape, dtype=bool)
    edges[:-1, :] |= labels[:-1, :] != labels[1:, :]
    edges[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return edges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="InstanSeg model name")
    parser.add_argument("--images", required=True, help="Directory holding the images")
    parser.add_argument("--pattern", required=True, help="Glob the images match")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--overlays", type=int, required=True, help="Images to draw the outlines on")
    parser.add_argument("--overlay-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.images, args.pattern)))
    mine = [path for index, path in enumerate(paths) if index % args.shards == args.shard]
    if not mine:
        raise SystemExit(f"Shard {args.shard} has no image to read in {args.images}")

    model = InstanSeg(args.model, verbosity=0)
    os.makedirs(args.overlay_dir, exist_ok=True)

    with open(args.output, "w") as output:
        for number, path in enumerate(mine):
            image = np.array(Image.open(path))
            labelled, _ = model.eval_small_image(image, None)
            # The model returns one label map per kind of object it was trained on;
            # the first is the nuclei.
            nuclei = np.asarray(labelled)[0, 0].astype("int32")
            measured = regionprops_table(nuclei, intensity_image=image.astype("float32"),
                                         properties=("label", "area", "centroid", "mean_intensity",
                                                     "axis_minor_length", "axis_major_length", "solidity"))
            name = os.path.basename(path)
            for index in range(len(measured["label"])):
                # The short axis over the long one: 1 for a circle, 0.5 for a nucleus twice as long as wide.
                major = float(measured["axis_major_length"][index])
                roundness = float(measured["axis_minor_length"][index]) / major if major else 1.0
                output.write(json.dumps({
                    "image": name,
                    "cell": int(measured["label"][index]),
                    "area_pixels": float(measured["area"][index]),
                    "row": round(float(measured["centroid-0"][index]), 1),
                    "column": round(float(measured["centroid-1"][index]), 1),
                    "mean_brightness": round(float(measured["mean_intensity"][index]), 1),
                    "roundness": round(roundness, 3),
                    "solidity": round(float(measured["solidity"][index]), 3),
                }) + "\n")
            print(f"{name}: {len(measured['label'])} cells", flush=True)

            if number < args.overlays:
                scaled = image.astype("float32")
                low, high = np.percentile(scaled, (1, 99.5))
                grey = np.clip((scaled - low) / max(high - low, 1) * 255, 0, 255).astype("uint8")
                picture = np.dstack([grey, grey, grey])
                picture[outline(nuclei)] = (255, 220, 0)
                Image.fromarray(picture).save(os.path.join(args.overlay_dir, f"{name.rsplit('.', 1)[0]}.png"))

    print(f"Shard {args.shard}: {len(mine)} images", flush=True)


if __name__ == "__main__":
    main()
