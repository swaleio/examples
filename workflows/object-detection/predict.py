"""Detects objects in every eval image with the fine-tuned detector, on a GPU.

Writes the detections in COCO results format, boxes as [x, y, width, height] in
pixels with a score, so scoring and drawing need no GPU.
"""

import argparse
import io
import json

import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of the fine-tuned detector")
    p.add_argument("--images", required=True, help="Parquet file of eval images")
    p.add_argument("--output", required=True, help="JSON file the detections are written to")
    p.add_argument("--threshold", type=float, default=0.05, help="Lowest score kept")
    args = p.parse_args()

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForObjectDetection.from_pretrained(args.model).cuda().eval()
    detections = []
    with torch.no_grad():
        for row in pq.read_table(args.images, columns=["image_id", "image"]).to_pylist():
            image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to("cuda")
            outputs = model(**inputs)
            result = processor.post_process_object_detection(
                outputs, threshold=args.threshold, target_sizes=[(image.height, image.width)])[0]
            for score, label, box in zip(result["scores"].tolist(), result["labels"].tolist(), result["boxes"].tolist()):
                x1, y1, x2, y2 = box
                detections.append({"image_id": row["image_id"], "category_id": label,
                                   "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                                   "score": round(score, 4)})
    with open(args.output, "w") as f:
        json.dump(detections, f)
    print(f"{len(detections)} detections")


if __name__ == "__main__":
    main()
