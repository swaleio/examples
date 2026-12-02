"""Checks bounding-box annotations and writes them in COCO format, on a CPU.

Reads each split's Parquet file, with an image column and a Hugging Face-style
objects column (bbox as [x, y, width, height] in pixels, and category). A box
with no area, or one that reaches outside its image, is dropped and counted.
Writes <split>.coco.json for each split, which training and scoring read.
"""

import argparse
import io
import json

import pyarrow.parquet as pq
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", required=True, help="name=path.parquet for each split")
    p.add_argument("--categories", required=True, help="Category names, separated by commas, in category-number order")
    p.add_argument("--output", required=True, help="Directory the COCO files are written to")
    args = p.parse_args()

    categories = [{"id": i, "name": name} for i, name in enumerate(args.categories.split(","))]
    for spec in args.splits:
        name, path = spec.split("=", 1)
        table = pq.read_table(path).to_pylist()
        images, annotations, dropped = [], [], 0
        for row in table:
            width, height = Image.open(io.BytesIO(row["image"]["bytes"])).size
            images.append({"id": row["image_id"], "width": width, "height": height})
            for bbox, category in zip(row["objects"]["bbox"], row["objects"]["category"]):
                x, y, w, h = bbox
                if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width + 1 or y + h > height + 1:
                    dropped += 1
                    continue
                annotations.append({"id": len(annotations) + 1, "image_id": row["image_id"], "category_id": category,
                                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
        with open(f"{args.output}/{name}.coco.json", "w") as f:
            json.dump({"images": images, "annotations": annotations, "categories": categories}, f)
        print(f"{name}: {len(images)} images, {len(annotations)} boxes kept, {dropped} dropped")


if __name__ == "__main__":
    main()
