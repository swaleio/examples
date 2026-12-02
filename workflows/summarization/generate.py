"""Generates an output for every eval source with a sequence-to-sequence model, on a GPU.

Used by the summarization and translation workflows. Writes each source, its
reference and the generated text to Parquet; scoring them needs no GPU.
"""

import argparse

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory or Hugging Face repo id of the model")
    p.add_argument("--eval", required=True, help="Parquet file with source and target columns")
    p.add_argument("--output", required=True, help="Parquet file the generated texts are written to")
    p.add_argument("--prefix", default="", help="Text put before every source, as in training")
    p.add_argument("--source-max-length", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).cuda().eval()
    rows = pq.read_table(args.eval).to_pylist()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            encoded = tokenizer([args.prefix + r["source"] for r in batch], truncation=True,
                                max_length=args.source_max_length, padding=True, return_tensors="pt").to("cuda")
            generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens, num_beams=4)
            outputs += tokenizer.batch_decode(generated, skip_special_tokens=True)
    pq.write_table(pa.table({"source": [r["source"] for r in rows], "reference": [r["target"] for r in rows],
                             "prediction": outputs}), args.output)
    print(f"generated {len(outputs)} outputs")


if __name__ == "__main__":
    main()
