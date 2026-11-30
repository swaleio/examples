"""Turns a labelled image dataset into chat-format training rows for a vision-language model, on a CPU.

Each row becomes a user turn holding the image and a question, and an assistant
turn holding the answer: the image's label. The images keep the Hugging Face
Image type, so TRL's SFT trainer receives them as images.
"""

import argparse
import io

from datasets import Dataset, Features, Image, List, Value, load_dataset
from PIL import Image as PILImage


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Parquet file with an image column (bytes) and a label column")
    p.add_argument("--labels", required=True, help="Label names, separated by commas, in label-number order")
    p.add_argument("--question", required=True, help="What the user asks about each image")
    p.add_argument("--image-column", default="image")
    p.add_argument("--label-column", default="labels")
    p.add_argument("--output", required=True, help="Parquet file the chat rows are written to")
    args = p.parse_args()

    labels = args.labels.split(",")
    source = load_dataset("parquet", data_files=args.data, split="train")
    rows = {"messages": [], "images": []}
    for row in source:
        image = PILImage.open(io.BytesIO(row[args.image_column]["bytes"])).convert("RGB")
        rows["images"].append([image])
        rows["messages"].append([
            {"role": "user", "content": [{"type": "image", "text": None},
                                         {"type": "text", "text": args.question}]},
            {"role": "assistant", "content": [{"type": "text", "text": labels[row[args.label_column]]}]},
        ])
    content = List({"type": Value("string"), "text": Value("string")})
    features = Features({"messages": List({"role": Value("string"), "content": content}), "images": List(Image())})
    Dataset.from_dict(rows, features=features).to_parquet(args.output)
    print(f"wrote {len(rows['messages'])} rows")


if __name__ == "__main__":
    main()
