"""Turns question and context pairs into overlapping token windows for extractive QA, on a CPU.

A context longer than one window is split into several, overlapping by --stride
tokens. Training windows are labelled with the answer's start and end token,
or with the first token when the answer is not inside the window. Evaluation
windows keep each token's character offsets in the context, so answers can be
read back out of the text later.
"""

import argparse

from datasets import load_dataset
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory whose tokenizer to use")
    p.add_argument("--train", required=True, help="Parquet file with id, question, context and answers columns")
    p.add_argument("--eval", required=True, help="Parquet file with id, question, context and answers columns")
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--output", required=True, help="Directory the train and eval windows are saved under")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    splits = load_dataset("parquet", data_files={"train": args.train, "eval": args.eval})

    def windows(batch):
        return tokenizer(
            [q.strip() for q in batch["question"]], batch["context"],
            truncation="only_second", max_length=args.max_length, stride=args.stride,
            return_overflowing_tokens=True, return_offsets_mapping=True, padding="max_length",
        )

    def train_windows(batch):
        encoded = windows(batch)
        starts, ends = [], []
        for i, offsets in enumerate(encoded["offset_mapping"]):
            example = encoded["overflow_to_sample_mapping"][i]
            answers = batch["answers"][example]
            sequence = encoded.sequence_ids(i)
            context = [t for t, s in enumerate(sequence) if s == 1]
            start_char = answers["answer_start"][0]
            end_char = start_char + len(answers["text"][0])
            if offsets[context[0]][0] > start_char or offsets[context[-1]][1] < end_char:
                starts.append(0)
                ends.append(0)
                continue
            starts.append(next(t for t in context if offsets[t][1] > start_char))
            ends.append(next(t for t in reversed(context) if offsets[t][0] < end_char))
        encoded["start_positions"] = starts
        encoded["end_positions"] = ends
        encoded.pop("offset_mapping")
        encoded.pop("overflow_to_sample_mapping")
        return encoded

    def eval_windows(batch):
        encoded = windows(batch)
        encoded["example_id"] = [batch["id"][e] for e in encoded.pop("overflow_to_sample_mapping")]
        encoded["offset_mapping"] = [
            [o if s == 1 else None for o, s in zip(offsets, encoded.sequence_ids(i))]
            for i, offsets in enumerate(encoded["offset_mapping"])
        ]
        return encoded

    columns = splits["train"].column_names
    train = splits["train"].map(train_windows, batched=True, remove_columns=columns)
    evaluation = splits["eval"].map(eval_windows, batched=True, remove_columns=columns)
    train.save_to_disk(f"{args.output}/train")
    evaluation.save_to_disk(f"{args.output}/eval")
    print(f"train: {len(splits['train'])} questions in {len(train)} windows")
    print(f"eval: {len(splits['eval'])} questions in {len(evaluation)} windows")


if __name__ == "__main__":
    main()
