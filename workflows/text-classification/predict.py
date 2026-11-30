"""Predicts a label, or a number, for every row of the tokenized eval split, on a GPU.

Writes the true and predicted values to Parquet; scoring them is a
separate step that needs no GPU.
"""

import argparse

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of the fine-tuned model")
    p.add_argument("--data", required=True, help="Directory of the tokenized eval split")
    p.add_argument("--output", required=True, help="Parquet file the predictions are written to")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).cuda().eval()
    rows = load_from_disk(args.data)
    labels = rows["label"]
    loader = DataLoader(
        rows.remove_columns(["label"]), batch_size=args.batch_size, collate_fn=DataCollatorWithPadding(tokenizer)
    )
    predictions = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in loader:
            logits = model(**{k: v.cuda() for k, v in batch.items()}).logits
            if model.config.num_labels == 1:
                predictions += logits[:, 0].float().tolist()
            else:
                predictions += logits.argmax(-1).tolist()
    pq.write_table(pa.table({"label": labels, "prediction": predictions}), args.output)
    print(f"predicted {len(predictions)} rows")


if __name__ == "__main__":
    main()
