"""Trains a SetFit few-shot classifier, on a GPU.

SetFit first fine-tunes a sentence-embedding model on pairs drawn from the few
labelled examples, then fits a classification head on the embeddings. Both
happen inside one SetFit Trainer.train() call, which is why training stays a
single script.
"""

import argparse

from datasets import load_dataset
from setfit import SetFitModel, Trainer, TrainingArguments


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory of the sentence-embedding model")
    p.add_argument("--train", required=True, help="Parquet file with text and label columns")
    p.add_argument("--labels", required=True, help="Label names, separated by commas, in label-number order")
    p.add_argument("--output", required=True, help="Directory the trained classifier is saved to")
    p.add_argument("--epochs", type=int, default=1)
    args = p.parse_args()

    model = SetFitModel.from_pretrained(args.model, labels=args.labels.split(","))
    trainer = Trainer(
        model=model,
        args=TrainingArguments(num_epochs=args.epochs, batch_size=16, report_to="none"),
        train_dataset=load_dataset("parquet", data_files=args.train, split="train"),
    )
    trainer.train()
    model.save_pretrained(args.output)


if __name__ == "__main__":
    main()
