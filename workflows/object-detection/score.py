"""Scores detections with the COCO mean average precision, on a CPU, with pycocotools.

Writes mAP over IoU thresholds 0.5 to 0.95, mAP at IoU 0.5 and 0.75, and recall
at 100 detections per image to a JSON file.
"""

import argparse
import json

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coco", required=True, help="COCO annotations of the eval images")
    p.add_argument("--detections", required=True, help="Detections in COCO results format")
    p.add_argument("--output", required=True, help="JSON file the scores are written to")
    args = p.parse_args()

    truth = COCO(args.coco)
    with open(args.detections) as f:
        found = json.load(f)
    evaluation = COCOeval(truth, truth.loadRes(found) if found else COCO(), "bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    stats = evaluation.stats
    scores = {"map": round(stats[0], 4), "map_50": round(stats[1], 4), "map_75": round(stats[2], 4),
              "recall_100": round(stats[8], 4), "detections": len(found)}
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
