"""Generates several images for each prompt of one shard with a diffusers pipeline, on a GPU.

Each image gets its own seed, so a run can be repeated image for image. The
generation loop is the one step of the workflow that stays a single script: it
holds the pipeline on one GPU and writes each image as soon as it is made.
"""

import argparse
import json
import os

import pyarrow.parquet as pq
import torch
from diffusers import DiffusionPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--per-prompt", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--guidance", type=float, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = [row for row in pq.read_table(args.prompts).to_pylist() if row["prompt_id"] % args.shards == args.shard]
    pipe = DiffusionPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    os.makedirs(args.images, exist_ok=True)
    with open(args.output, "w") as output:
        for row in rows:
            seeds = [row["prompt_id"] * args.per_prompt + i for i in range(args.per_prompt)]
            images = pipe(
                prompt=[row["prompt"]] * args.per_prompt,
                generator=[torch.Generator("cuda").manual_seed(seed) for seed in seeds],
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                height=args.size,
                width=args.size,
            ).images
            for seed, image in zip(seeds, images):
                file = f"{row['prompt_id']:05d}-{seed}.png"
                image.save(os.path.join(args.images, file))
                output.write(json.dumps({"prompt_id": row["prompt_id"], "prompt": row["prompt"],
                                         "seed": seed, "file": file}) + "\n")
            output.flush()
            print(f"Prompt {row['prompt_id']}: {len(images)} images", flush=True)


if __name__ == "__main__":
    main()
