"""Draws the detections above a score on a few eval images, on a CPU."""

import argparse
import io
import json
import os
from collections import defaultdict

import pyarrow.parquet as pq
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="Parquet file of eval images")
    p.add_argument("--detections", required=True, help="Detections in COCO results format")
    p.add_argument("--coco", required=True, help="COCO file whose categories name the labels")
    p.add_argument("--output", required=True, help="Directory the drawn images are written to")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--min-score", type=float, default=0.5)
    args = p.parse_args()

    with open(args.coco) as f:
        names = {c["id"]: c["name"] for c in json.load(f)["categories"]}
    by_image = defaultdict(list)
    with open(args.detections) as f:
        for d in json.load(f):
            if d["score"] >= args.min_score:
                by_image[d["image_id"]].append(d)
    os.makedirs(args.output, exist_ok=True)
    for row in pq.read_table(args.images, columns=["image_id", "image"]).to_pylist()[:args.samples]:
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        draw = ImageDraw.Draw(image)
        for d in by_image[row["image_id"]]:
            x, y, w, h = d["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline="red", width=3)
            draw.text((x + 4, y + 4), f"{names[d['category_id']]} {d['score']:.2f}", fill="red")
        image.save(f"{args.output}/{row['image_id']}.jpg")
        print(row["image_id"], len(by_image[row["image_id"]]), "boxes")


if __name__ == "__main__":
    main()
