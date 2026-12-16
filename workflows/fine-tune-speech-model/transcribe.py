"""Transcribes the held-out clips with one model, on a GPU.

The same script runs for the model as it came and for the fine-tuned one, so
the two transcripts are made the same way and can be compared directly.
"""

import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio import SAMPLE_RATE, rows_of  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--clips", required=True, help="Parquet file of the clips to transcribe")
    parser.add_argument("--language", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", required=True, help="JSONL file of references and transcripts")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model, language=args.language, task="transcribe")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model).to("cuda").eval()

    rows = list(rows_of(args.clips))
    print(f"Transcribing {len(rows)} clips with {os.path.basename(args.model)}", flush=True)

    with open(args.output, "w") as output, torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            features = processor.feature_extractor([row["audio"] for row in batch],
                                                   sampling_rate=SAMPLE_RATE, return_tensors="pt")
            spoken = model.generate(features.input_features.to("cuda", dtype=model.dtype),
                                    language=args.language, task="transcribe", max_new_tokens=200)
            for row, text in zip(batch, processor.batch_decode(spoken, skip_special_tokens=True)):
                output.write(json.dumps({"clip": row["clip"], "reference": row["text"],
                                         "transcript": text.strip()}) + "\n")
            output.flush()
            print(f"{min(start + args.batch_size, len(rows))} of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
