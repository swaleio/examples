"""Embeds every clip's picture, and the search queries, with one model, on a GPU.

The model puts pictures and sentences in the same space, so a query's vector
can be compared with a clip's. Both are written out for the run's last step to
rank.
"""

import argparse
import glob
import json
import os

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--frames", required=True, help="Directory of one picture per clip")
    parser.add_argument("--queries", nargs="*", default=[], help="Sentences to embed as well")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", required=True, help="JSONL file of names and vectors")
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to("cuda").eval()

    paths = sorted(glob.glob(os.path.join(args.frames, "*.jpg")))
    if not paths:
        raise SystemExit(f"No picture in {args.frames}")

    with open(args.output, "w") as output, torch.no_grad():
        for start in range(0, len(paths), args.batch_size):
            batch = paths[start:start + args.batch_size]
            pictures = processor(images=[Image.open(path).convert("RGB") for path in batch],
                                 return_tensors="pt").to("cuda")
            vectors = model.get_image_features(**pictures).pooler_output
            vectors = vectors / vectors.norm(dim=-1, keepdim=True)
            for path, vector in zip(batch, vectors.cpu().tolist()):
                output.write(json.dumps({"kind": "clip", "name": os.path.basename(path).rsplit(".", 1)[0],
                                         "embedding": vector}) + "\n")
            print(f"{min(start + args.batch_size, len(paths))} of {len(paths)} clips", flush=True)

        if args.queries:
            # The model was trained on sentences padded to 64 tokens.
            sentences = processor(text=args.queries, padding="max_length", max_length=64, truncation=True,
                                  return_tensors="pt").to("cuda")
            vectors = model.get_text_features(**sentences).pooler_output
            vectors = vectors / vectors.norm(dim=-1, keepdim=True)
            for query, vector in zip(args.queries, vectors.cpu().tolist()):
                output.write(json.dumps({"kind": "query", "name": query, "embedding": vector}) + "\n")
            print(f"{len(args.queries)} queries embedded", flush=True)


if __name__ == "__main__":
    main()
