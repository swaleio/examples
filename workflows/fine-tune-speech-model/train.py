"""Fine-tunes a speech recognition model on one language's clips, on a GPU.

The clips are turned into the spectrogram the model expects and the sentences
into token sequences, both by the model's own processor, so nothing here
depends on how a particular model prepares its input. Training is one
Trainer.train() call, the one step of the workflow that stays a single script.
"""

import argparse
import os
import sys

import torch
from transformers import (AutoModelForSpeechSeq2Seq, AutoProcessor, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio import SAMPLE_RATE, rows_of  # noqa: E402


class Clips(torch.utils.data.Dataset):
    def __init__(self, path, processor):
        self.rows = list(rows_of(path))
        self.processor = processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        features = self.processor.feature_extractor(row["audio"], sampling_rate=SAMPLE_RATE)
        labels = self.processor.tokenizer(text_target=row["text"]).input_ids
        return {"input_features": features.input_features[0], "labels": labels}


def collate(processor):
    def collated(batch):
        features = processor.feature_extractor.pad(
            [{"input_features": item["input_features"]} for item in batch], return_tensors="pt")
        labels = processor.tokenizer.pad([{"input_ids": item["labels"]} for item in batch], return_tensors="pt")
        # Padding is masked out so it is not learned, and the opening token is dropped
        # because the model adds it again itself.
        masked = labels.input_ids.masked_fill(labels.attention_mask == 0, -100)
        if (masked[:, 0] == processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")).all():
            masked = masked[:, 1:]
        features["labels"] = masked
        return features
    return collated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--train", required=True, help="Parquet file of training clips")
    parser.add_argument("--language", required=True, help="Language of the clips, as the model names it")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--output", required=True, help="Directory the fine-tuned model is written to")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model, language=args.language, task="transcribe")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model)
    model.generation_config.language = args.language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    clips = Clips(args.train, processor)
    print(f"Training on {len(clips)} clips in {args.language}", flush=True)

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=os.path.join(args.output, "checkpoints"),
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            warmup_steps=min(50, max(1, args.steps // 10)),
            max_steps=args.steps,
            bf16=torch.cuda.is_available(),
            logging_steps=10,
            save_strategy="no",
            report_to=[],
            remove_unused_columns=False,
        ),
        train_dataset=clips,
        data_collator=collate(processor),
    )
    trainer.train()

    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    print(f"Fine-tuned model written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
