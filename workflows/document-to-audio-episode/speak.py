"""Voices one part of the script with a dialogue model, on a GPU.

The model is given the two speakers' lines together, so it reads them as one
exchange rather than as separate sentences. The audio comes back as samples,
which are written as a WAV file for FFmpeg to join. Generating a part is the
one step of the workflow that stays a single script.
"""

import argparse
import wave

import numpy as np
import torch
from transformers import AutoProcessor, DiaForConditionalGeneration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--script", required=True, help="Text file holding this part's lines")
    parser.add_argument("--audio-tokens", type=int, required=True, help="Longest audio to generate, in tokens")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True, help="WAV file the audio is written to")
    args = parser.parse_args()

    with open(args.script) as file:
        lines = file.read().strip()

    processor = AutoProcessor.from_pretrained(args.model)
    model = DiaForConditionalGeneration.from_pretrained(args.model).to("cuda").eval()
    inputs = processor(text=[lines], padding=True, return_tensors="pt").to("cuda")

    torch.manual_seed(args.seed)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=args.audio_tokens)
    audio = processor.batch_decode(generated)[0]

    samples = audio.cpu().float().numpy() if hasattr(audio, "cpu") else np.asarray(audio, dtype=np.float32)
    samples = np.clip(samples.reshape(-1), -1.0, 1.0)
    rate = int(getattr(processor.feature_extractor, "sampling_rate", 44100))
    with wave.open(args.output, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((samples * 32767).astype("<i2").tobytes())
    print(f"{len(samples) / rate:.1f} seconds of audio at {rate} Hz for: {lines[:80]}")


if __name__ == "__main__":
    main()
