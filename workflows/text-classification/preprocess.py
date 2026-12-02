"""Tokenizes the train and eval splits for sequence classification, on a CPU.

Writes each split with datasets' save_to_disk, so the training task loads token
ids instead of text and holds no GPU while tokenizing.
"""

import argparse

from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory whose tokenizer to use")
    p.add_argument("--train", required=True, help="Parquet file with text and label columns")
    p.add_argument("--eval", required=True, help="Parquet file with text and label columns")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--output", required=True, help="Directory the tokenized splits are saved under")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    splits = load_dataset("parquet", data_files={"train": args.train, "eval": args.eval})

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    tokenized = splits.map(tokenize, batched=True, remove_columns=["text"])
    for name, split in tokenized.items():
        split.save_to_disk(f"{args.output}/{name}")
        print(f"{name}: {len(split)} rows, longest {max(len(ids) for ids in split['input_ids'])} tokens")


if __name__ == "__main__":
    main()
