"""Tokenizes source and target texts for a sequence-to-sequence model, on a CPU.

Used by the summarization and translation workflows. Writes the tokenized train
and eval splits with datasets' save_to_disk.
"""

import argparse

from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory whose tokenizer to use")
    p.add_argument("--train", required=True, help="Parquet file with source and target columns")
    p.add_argument("--eval", required=True, help="Parquet file with source and target columns")
    p.add_argument("--prefix", default="", help="Text put before every source, such as 'summarize: ' for T5")
    p.add_argument("--source-max-length", type=int, default=512)
    p.add_argument("--target-max-length", type=int, default=128)
    p.add_argument("--output", required=True, help="Directory the tokenized splits are saved under")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    splits = load_dataset("parquet", data_files={"train": args.train, "eval": args.eval})

    def tokenize(batch):
        encoded = tokenizer([args.prefix + s for s in batch["source"]], truncation=True, max_length=args.source_max_length)
        encoded["labels"] = tokenizer(text_target=batch["target"], truncation=True, max_length=args.target_max_length)["input_ids"]
        return encoded

    tokenized = splits.map(tokenize, batched=True, remove_columns=["source", "target"])
    for name, split in tokenized.items():
        split.save_to_disk(f"{args.output}/{name}")
        print(f"{name}: {len(split)} rows")


if __name__ == "__main__":
    main()
