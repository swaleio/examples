"""Predicts a label, or a number, for every prepared eval image, on a GPU.

Writes the true and predicted values to Parquet; scoring them needs no GPU.
"""

import argparse

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import load_from_disk
from transformers import AutoModelForImageClassification


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of the fine-tuned model")
    p.add_argument("--data", required=True, help="Directory of the prepared eval split")
    p.add_argument("--output", required=True, help="Parquet file the predictions are written to")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    model = AutoModelForImageClassification.from_pretrained(args.model).cuda().eval()
    rows = load_from_disk(args.data).with_format("torch")
    predictions = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(rows), args.batch_size):
            pixels = rows[start:start + args.batch_size]["pixel_values"].cuda()
            logits = model(pixel_values=pixels).logits
            if model.config.num_labels == 1:
                predictions += logits[:, 0].float().tolist()
            else:
                predictions += logits.argmax(-1).tolist()
    pq.write_table(pa.table({"label": rows["labels"].tolist(), "prediction": predictions}), args.output)
    print(f"predicted {len(predictions)} images")


if __name__ == "__main__":
    main()
