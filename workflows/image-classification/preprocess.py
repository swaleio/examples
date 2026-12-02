"""Checks, resizes and normalizes images for a vision model, on a CPU.

Every image is decoded and checked; one that cannot be decoded is dropped and
counted. The rest are converted to RGB, resized to the model's input size and
normalized with the model's own mean and standard deviation, read from its
preprocessor_config.json. Each split is written as one file of float32 pixel
arrays, its labels and its shape, which the training task memory-maps, so it
spends its GPU time training.
"""

import argparse
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of the model, holding preprocessor_config.json")
    p.add_argument("--train", required=True, help="Parquet file with image (bytes) and label columns")
    p.add_argument("--eval", required=True, help="Parquet file with image (bytes) and label columns")
    p.add_argument("--label-type", choices=["int", "float"], default="int")
    p.add_argument("--output", required=True, help="Directory the prepared splits are written under")
    args = p.parse_args()

    with open(f"{args.model}/preprocessor_config.json") as f:
        config = json.load(f)
    # Older configs give the size as one number, newer ones as height and width.
    size = config.get("size", 224)
    if isinstance(size, int):
        height = width = size
    else:
        height, width = size.get("height", size.get("shortest_edge", 224)), size.get("width", size.get("shortest_edge", 224))
    mean = np.array(config.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)[:, None, None]
    std = np.array(config.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)[:, None, None]

    for name, path in [("train", args.train), ("eval", args.eval)]:
        directory = f"{args.output}/{name}"
        os.makedirs(directory, exist_ok=True)
        labels, dropped = [], 0
        with open(f"{directory}/pixels.f32", "wb") as pixels:
            for batch in pq.ParquetFile(path).iter_batches(columns=["image", "label"], batch_size=256):
                for row in batch.to_pylist():
                    try:
                        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                    except Exception:
                        dropped += 1
                        continue
                    array = np.asarray(image.resize((width, height), Image.BICUBIC), dtype=np.float32) / 255.0
                    pixels.write(((array.transpose(2, 0, 1) - mean) / std).astype(np.float32).tobytes())
                    labels.append(row["label"])
        np.save(f"{directory}/labels.npy", np.array(labels, dtype=np.int64 if args.label_type == "int" else np.float32))
        with open(f"{directory}/shape.json", "w") as f:
            json.dump({"count": len(labels), "height": height, "width": width}, f)
        print(f"{name}: {len(labels)} images, {dropped} could not be decoded, {width}x{height}")


if __name__ == "__main__":
    main()
