"""Checks, resizes and normalises images for a vision model, on a CPU.

Every image is decoded and checked; one that cannot be decoded is dropped and
counted. The rest are converted to RGB, resized to the model's input size and
normalised with the model's own mean and standard deviation, read from its
preprocessor_config.json, and saved as float32 pixel arrays with datasets'
save_to_disk, so the training task spends its GPU time training.
"""

import argparse
import io
import json

import numpy as np
from datasets import Dataset, Features, Sequence, Value, load_dataset
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of the model, holding preprocessor_config.json")
    p.add_argument("--train", required=True, help="Parquet file with image (bytes) and label columns")
    p.add_argument("--eval", required=True, help="Parquet file with image (bytes) and label columns")
    p.add_argument("--label-type", choices=["int", "float"], default="int")
    p.add_argument("--output", required=True, help="Directory the prepared splits are saved under")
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

    splits = load_dataset("parquet", data_files={"train": args.train, "eval": args.eval})
    for name, split in splits.items():
        pixels, labels, dropped = [], [], 0
        for row in split:
            try:
                image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            except Exception:
                dropped += 1
                continue
            array = np.asarray(image.resize((width, height), Image.BICUBIC), dtype=np.float32) / 255.0
            pixels.append(((array.transpose(2, 0, 1) - mean) / std).astype(np.float32))
            labels.append(row["label"])
        features = Features({
            "pixel_values": Sequence(Sequence(Sequence(Value("float32")))),
            "labels": Value("int64" if args.label_type == "int" else "float32"),
        })
        Dataset.from_dict({"pixel_values": pixels, "labels": labels}, features=features).save_to_disk(f"{args.output}/{name}")
        print(f"{name}: {len(labels)} images, {dropped} could not be decoded, {width}x{height}")


if __name__ == "__main__":
    main()
