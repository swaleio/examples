"""Generates the frames of one clip from a prompt with a text-to-video model, on a GPU.

The frames are written as images for FFmpeg to encode, which keeps the video
codec out of the GPU task. Generation is the one step of the workflow that
stays a single script: it holds the pipeline on one GPU for the whole clip.
"""

import argparse
import os

import torch
from diffusers import AutoencoderKLWan, WanPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--guidance", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True, help="Directory the frames are written to")
    args = parser.parse_args()

    # The decoder stays in full precision, as the model card asks; everything else is bfloat16.
    decoder = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model, vae=decoder, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    frames = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt or None,
        width=args.width,
        height=args.height,
        num_frames=args.frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=torch.Generator("cuda").manual_seed(args.seed),
        # The pipeline returns an array by default; images are what the encoder reads.
        output_type="pil",
    ).frames[0]

    os.makedirs(args.output, exist_ok=True)
    for number, frame in enumerate(frames, start=1):
        frame.save(os.path.join(args.output, f"frame_{number:04d}.png"))
    print(f"{len(frames)} frames of {args.width}x{args.height} for: {args.prompt}")


if __name__ == "__main__":
    main()
