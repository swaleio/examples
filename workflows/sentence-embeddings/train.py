"""Fine-tunes a sentence-embedding model on (anchor, positive) pairs, on a GPU.

Uses multiple-negatives ranking loss: within a batch, every other pair's
positive is a negative, so plain pairs are enough. The training loop is the one
step of the workflow that stays a single script.
"""

import argparse

from datasets import load_dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import MultipleNegativesRankingLoss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face repo id or directory of the model to fine-tune")
    p.add_argument("--pairs", required=True, help="Parquet file with anchor and positive columns")
    p.add_argument("--output", required=True, help="Directory the fine-tuned model is saved to")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    model = SentenceTransformer(args.model)
    pairs = load_dataset("parquet", data_files=args.pairs, split="train")
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=f"{args.output}-checkpoints",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=2e-5,
            bf16=True,
            # Two copies of one text in a batch would count as a negative of itself.
            batch_sampler="no_duplicates",
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=pairs,
        loss=MultipleNegativesRankingLoss(model),
    )
    trainer.train()
    model.save(args.output)


if __name__ == "__main__":
    main()
