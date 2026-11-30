"""Fine-tunes an object detector on images and COCO annotations, on a GPU.

The image processor resizes each image and turns its boxes into the targets
the detector trains on. The training loop is the one step of the workflow that
stays a single script: it holds the model, the optimizer and the batches
together on one GPU.
"""

import argparse
import io
import json
from collections import defaultdict

import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection, Trainer, TrainingArguments


class Detections(torch.utils.data.Dataset):
    def __init__(self, parquet, coco, processor):
        self.rows = pq.read_table(parquet, columns=["image_id", "image"]).to_pylist()
        with open(coco) as f:
            self.boxes = defaultdict(list)
            for annotation in json.load(f)["annotations"]:
                self.boxes[annotation["image_id"]].append(annotation)
        self.processor = processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        target = {"image_id": row["image_id"], "annotations": self.boxes[row["image_id"]]}
        encoded = self.processor(images=image, annotations=target, return_tensors="pt")
        return {"pixel_values": encoded["pixel_values"][0], "labels": encoded["labels"][0]}


def collate(batch):
    return {"pixel_values": torch.stack([b["pixel_values"] for b in batch]), "labels": [b["labels"] for b in batch]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hub repo id or directory of the detector to fine-tune")
    p.add_argument("--train", required=True, help="Parquet file of training images")
    p.add_argument("--coco", required=True, help="COCO annotations of the training images")
    p.add_argument("--categories", required=True, help="Category names, separated by commas, in category-number order")
    p.add_argument("--output", required=True, help="Directory the fine-tuned detector is saved to")
    p.add_argument("--epochs", type=float, default=30)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    categories = args.categories.split(",")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForObjectDetection.from_pretrained(
        args.model,
        num_labels=len(categories),
        id2label=dict(enumerate(categories)),
        label2id={name: i for i, name in enumerate(categories)},
        ignore_mismatched_sizes=True,
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{args.output}-checkpoints",
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            warmup_steps=100,
            max_grad_norm=0.1,
            save_strategy="no",
            # Worker processes hand batches over through /dev/shm, which a container keeps
            # small by default; a batch of full-size images does not fit, so load in-process.
            dataloader_num_workers=0,
            remove_unused_columns=False,
            report_to="none",
        ),
        train_dataset=Detections(args.train, args.coco, processor),
        data_collator=collate,
    )
    trainer.train()
    trainer.save_model(args.output)
    processor.save_pretrained(args.output)


if __name__ == "__main__":
    main()
