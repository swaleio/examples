"""Fine-tunes a sequence-to-sequence model on tokenized splits, on a GPU.

Used by the summarization and translation workflows. The training loop is the
one step that stays a single script: it holds the model, the optimizer and the
batches together on one GPU.
"""

import argparse

from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory of the model to fine-tune")
    p.add_argument("--data", required=True, help="Directory holding the tokenized train and eval splits")
    p.add_argument("--output", required=True, help="Directory the fine-tuned model is saved to")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bf16", action="store_true", help="Train in bfloat16 mixed precision")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=f"{args.output}-checkpoints",
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            eval_strategy="epoch",
            save_strategy="no",
            bf16=args.bf16,
            dataloader_num_workers=2,
            report_to="none",
        ),
        train_dataset=load_from_disk(f"{args.data}/train"),
        eval_dataset=load_from_disk(f"{args.data}/eval"),
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
