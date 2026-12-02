"""Fine-tunes a token-classification model on tokenized, tag-aligned splits, on a GPU.

The training loop is the one step of the workflow that stays a single script:
it holds the model, the optimizer and the batches together on one GPU.
"""

import argparse
import json

from datasets import load_from_disk
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory of the model to fine-tune")
    p.add_argument("--data", required=True, help="Directory holding the tokenized splits and labels.json")
    p.add_argument("--output", required=True, help="Directory the fine-tuned model is saved to")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    with open(f"{args.data}/labels.json") as f:
        labels = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{args.output}-checkpoints",
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            eval_strategy="epoch",
            save_strategy="no",
            bf16=True,
            dataloader_num_workers=2,
            report_to="none",
        ),
        train_dataset=load_from_disk(f"{args.data}/train").remove_columns(["tokens"]),
        eval_dataset=load_from_disk(f"{args.data}/eval").remove_columns(["tokens"]),
        data_collator=DataCollatorForTokenClassification(tokenizer),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
