"""Fine-tunes a sequence-classification or regression model on tokenized splits, on a GPU.

The training loop is the one step of the workflow that stays a single script:
it holds the model, the optimizer and the batches together on one GPU.
"""

import argparse

from datasets import Value, load_from_disk
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory of the model to fine-tune")
    p.add_argument("--data", required=True, help="Directory holding the tokenized train and eval splits")
    p.add_argument("--labels", help="Label names, separated by commas, in label-number order")
    p.add_argument("--regression", action="store_true", help="Predict one number per text instead of a class")
    p.add_argument("--output", required=True, help="Directory the fine-tuned model is saved to")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train = load_from_disk(f"{args.data}/train")
    evaluation = load_from_disk(f"{args.data}/eval")
    if args.regression:
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1, problem_type="regression")
        train = train.cast_column("label", Value("float32"))
        evaluation = evaluation.cast_column("label", Value("float32"))
    else:
        labels = args.labels.split(",")
        model = AutoModelForSequenceClassification.from_pretrained(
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
        train_dataset=train,
        eval_dataset=evaluation,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
