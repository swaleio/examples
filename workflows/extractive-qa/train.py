"""Fine-tunes an extractive question-answering model on labelled windows, on a GPU.

The training loop is the one step of the workflow that stays a single script:
it holds the model, the optimizer and the batches together on one GPU.
"""

import argparse

from datasets import load_from_disk
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, Trainer, TrainingArguments


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory of the model to fine-tune")
    p.add_argument("--data", required=True, help="Directory holding the tokenized train windows")
    p.add_argument("--output", required=True, help="Directory the fine-tuned model is saved to")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--learning-rate", type=float, default=3e-5)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{args.output}-checkpoints",
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            save_strategy="no",
            bf16=True,
            dataloader_num_workers=2,
            report_to="none",
        ),
        train_dataset=load_from_disk(f"{args.data}/train"),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
