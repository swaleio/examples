"""Scores every token of every eval window as an answer start and end, on a GPU.

Writes one JSON line per window with its example id, its token offsets and the
start and end scores; picking the answers from them needs no GPU.
"""

import argparse
import json

import torch
from datasets import load_from_disk
from transformers import AutoModelForQuestionAnswering


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of the fine-tuned model")
    p.add_argument("--data", required=True, help="Directory of the tokenized eval windows")
    p.add_argument("--output", required=True, help="JSON Lines file the scores are written to")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    model = AutoModelForQuestionAnswering.from_pretrained(args.model).cuda().eval()
    windows = load_from_disk(args.data)
    inputs = [c for c in ("input_ids", "attention_mask", "token_type_ids") if c in windows.column_names]
    with open(args.output, "w") as out, torch.no_grad():
        for start in range(0, len(windows), args.batch_size):
            batch = windows[start:start + args.batch_size]
            tensors = {c: torch.tensor(batch[c]).cuda() for c in inputs}
            result = model(**tensors)
            for i in range(len(batch["example_id"])):
                out.write(json.dumps({
                    "example_id": batch["example_id"][i],
                    "offsets": batch["offset_mapping"][i],
                    "start": [round(x, 4) for x in result.start_logits[i].float().tolist()],
                    "end": [round(x, 4) for x in result.end_logits[i].float().tolist()],
                }) + "\n")
    print(f"scored {len(windows)} windows")


if __name__ == "__main__":
    main()
