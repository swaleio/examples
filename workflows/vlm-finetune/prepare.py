"""Turns a labelled image dataset into chat-format training rows for a vision-language model, on a CPU.

Each row becomes a prompt, a user turn holding the image and a question, and a
completion, an assistant turn holding the answer: the image's label. With prompt
and completion columns, TRL's SFT trainer computes the loss on the answer alone;
over whole conversations, the image's many tokens drown the label out and the
model barely learns it. The images keep the Hugging Face Image type, so the
trainer receives them as images.
"""

import argparse
import io

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Features, Image, List, Value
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
    source = pq.read_table(args.data, columns=[args.image_column, args.label_column]).to_pylist()
    rows = {"prompt": [], "completion": [], "images": []}
    for row in source:
        image = PILImage.open(io.BytesIO(row[args.image_column]["bytes"])).convert("RGB")
        rows["images"].append([image])
        rows["prompt"].append([{"role": "user", "content": [{"type": "image", "text": None},
                                                             {"type": "text", "text": args.question}]}])
        rows["completion"].append([{"role": "assistant",
                                    "content": [{"type": "text", "text": labels[row[args.label_column]]}]}])
    content = List({"type": Value("string"), "text": Value("string")})
    turns = List({"role": Value("string"), "content": content})
    features = Features({"prompt": turns, "completion": turns, "images": List(Image())})
    # Written with PyArrow and the features' schema: building a datasets Dataset in memory
    # fails with a MonthDayNano pickling error until the fix in
    # https://github.com/huggingface/datasets/pull/8790 is released.
    pq.write_table(pa.Table.from_pydict(features.encode_batch(rows), schema=features.arrow_schema), args.output)
    print(f"wrote {len(rows['prompt'])} rows")


if __name__ == "__main__":
    main()
