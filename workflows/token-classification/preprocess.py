"""Tokenizes word-split sentences and aligns their tags to sub-word tokens, on a CPU.

The first sub-word token of each word gets the word's tag; the others, and the
special tokens, get -100 so the loss ignores them. The label list, read from the
training split, is saved beside the splits.
"""

import argparse
import json

from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory whose tokenizer to use")
    p.add_argument("--train", required=True, help="Parquet file with tokens and tags columns")
    p.add_argument("--eval", required=True, help="Parquet file with tokens and tags columns")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--output", required=True, help="Directory the tokenized splits and labels.json are saved under")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    splits = load_dataset("parquet", data_files={"train": args.train, "eval": args.eval})
    tags = sorted({tag for row in splits["train"]["tags"] for tag in row} | {"O"}, key=lambda t: (t != "O", t))
    label_id = {tag: i for i, tag in enumerate(tags)}

    def tokenize(batch):
        encoded = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True, max_length=args.max_length)
        labels = []
        for i, word_tags in enumerate(batch["tags"]):
            previous, row = None, []
            for word in encoded.word_ids(batch_index=i):
                # A tag the training split never had counts as O.
                row.append(-100 if word is None or word == previous else label_id.get(word_tags[word], 0))
                previous = word
            labels.append(row)
        encoded["labels"] = labels
        return encoded

    tokenized = splits.map(tokenize, batched=True, remove_columns=["tags"])
    for name, split in tokenized.items():
        split.save_to_disk(f"{args.output}/{name}")
        print(f"{name}: {len(split)} sentences")
    with open(f"{args.output}/labels.json", "w") as f:
        json.dump(tags, f)
    print(f"{len(tags)} labels")


if __name__ == "__main__":
    main()
