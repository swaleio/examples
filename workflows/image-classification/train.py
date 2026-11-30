"""Fine-tunes an image classification or regression model on prepared pixel arrays, on a GPU.

The training loop is the one step of the workflow that stays a single script:
it holds the model, the optimizer and the batches together on one GPU.
"""

import argparse

from datasets import load_from_disk
from transformers import AutoImageProcessor, AutoModelForImageClassification, Trainer, TrainingArguments


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hub repo id or directory of the model to fine-tune")
    p.add_argument("--data", required=True, help="Directory holding the prepared train and eval splits")
    p.add_argument("--labels", help="Label names, separated by commas, in label-number order")
    p.add_argument("--regression", action="store_true", help="Predict one number per image instead of a class")
    p.add_argument("--output", required=True, help="Directory the fine-tuned model is saved to")
    p.add_argument("--epochs", type=float, default=5)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    if args.regression:
        model = AutoModelForImageClassification.from_pretrained(
            args.model, num_labels=1, problem_type="regression", ignore_mismatched_sizes=True)
    else:
        labels = args.labels.split(",")
        model = AutoModelForImageClassification.from_pretrained(
            args.model,
            num_labels=len(labels),
            id2label=dict(enumerate(labels)),
            label2id={label: i for i, label in enumerate(labels)},
            ignore_mismatched_sizes=True,
        )
    train = load_from_disk(f"{args.data}/train").with_format("torch")
    evaluation = load_from_disk(f"{args.data}/eval").with_format("torch")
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
            # The pixels are already prepared. Worker processes would hand batches over through
            # /dev/shm, which a container keeps small by default, so load in-process.
            dataloader_num_workers=0,
            remove_unused_columns=False,
            report_to="none",
        ),
        train_dataset=train,
        eval_dataset=evaluation,
    )
    trainer.train()
    trainer.save_model(args.output)
    AutoImageProcessor.from_pretrained(args.model).save_pretrained(args.output)


if __name__ == "__main__":
    main()
