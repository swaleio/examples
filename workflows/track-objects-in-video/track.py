"""Finds the named objects on the first frame and follows them through the video, on a GPU.

Two models do the work. The first takes the names as plain words and draws a
box around each thing it finds on the first frame. The second takes those boxes
and follows the objects from frame to frame, giving a mask per object per
frame. Both run in one script, which is the one step of the workflow that holds
a GPU.
"""

import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2VideoModel,
                          Sam2VideoProcessor)

COLOURS = [(255, 86, 86), (86, 170, 255), (120, 220, 120), (255, 200, 60),
           (210, 120, 255), (90, 220, 220), (255, 140, 190), (180, 180, 180)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", required=True, help="The model that turns names into boxes")
    parser.add_argument("--tracker", required=True, help="The model that follows the objects")
    parser.add_argument("--frames", required=True, help="Directory of the video's frames")
    parser.add_argument("--objects", required=True, help="What to look for, lower case, each ending in a dot")
    parser.add_argument("--box-threshold", type=float, default=0.3)
    parser.add_argument("--max-objects", type=int, default=6)
    parser.add_argument("--overlays", required=True, help="Directory the drawn frames are written to")
    parser.add_argument("--output", required=True, help="JSONL file of where each object was, frame by frame")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.frames, "*.jpg")))
    if not paths:
        raise SystemExit(f"No frame in {args.frames}")
    frames = [Image.open(path).convert("RGB") for path in paths]
    width, height = frames[0].size
    print(f"{len(frames)} frames of {width}x{height}", flush=True)

    detector_processor = AutoProcessor.from_pretrained(args.detector)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(args.detector).to("cuda").eval()
    with torch.no_grad():
        inputs = detector_processor(images=frames[0], text=args.objects, return_tensors="pt").to("cuda")
        outputs = detector(**inputs)

    # The names are the phrases between the dots; each box scores every word of them. A box is
    # named after the phrase of its best-scoring word, so it never carries two names at once.
    tokenizer = detector_processor.tokenizer
    ids = inputs.input_ids[0].tolist()
    dot = tokenizer.convert_tokens_to_ids(".")
    spans, span = [], []
    for position, token in enumerate(ids):
        if token == dot or token in tokenizer.all_special_ids:
            if span:
                spans.append(span)
            span = []
        else:
            span.append(position)
    names = [tokenizer.decode([ids[position] for position in each]) for each in spans]
    words = [position for each in spans for position in each]
    phrase_of_word = [number for number, each in enumerate(spans) for _ in each]

    scores, best = outputs.logits[0, :, words].sigmoid().max(-1)
    kept = torch.nonzero(scores > args.box_threshold).flatten()
    kept = kept[scores[kept].argsort(descending=True)][:args.max_objects].tolist()
    objects = []
    for number, query in enumerate(kept):
        centre_x, centre_y, box_width, box_height = outputs.pred_boxes[0, query].tolist()
        box = [(centre_x - box_width / 2) * width, (centre_y - box_height / 2) * height,
               (centre_x + box_width / 2) * width, (centre_y + box_height / 2) * height]
        objects.append({"object_id": number + 1,
                        "name": names[phrase_of_word[int(best[query])]],
                        "score": round(float(scores[query]), 3),
                        "box": [round(value, 1) for value in box]})
    if not objects:
        raise SystemExit(f"Nothing matching {args.objects!r} was found on the first frame")
    for each in objects:
        print(f"object {each['object_id']}: {each['name']} at {each['box']} ({each['score']})", flush=True)

    tracker_processor = Sam2VideoProcessor.from_pretrained(args.tracker)
    tracker = Sam2VideoModel.from_pretrained(args.tracker).to("cuda", dtype=torch.bfloat16).eval()
    session = tracker_processor.init_video_session(video=frames, inference_device="cuda",
                                                   dtype=torch.bfloat16)
    tracker_processor.add_inputs_to_inference_session(
        inference_session=session, frame_idx=0,
        obj_ids=[each["object_id"] for each in objects],
        input_boxes=[[each["box"] for each in objects]])

    os.makedirs(args.overlays, exist_ok=True)
    names = {each["object_id"]: each["name"] for each in objects}
    with open(args.output, "w") as output, torch.no_grad():
        for step in tracker.propagate_in_video_iterator(session, start_frame_idx=0):
            masks = tracker_processor.post_process_masks(
                [step.pred_masks], original_sizes=[[session.video_height, session.video_width]],
                binarize=True)[0]
            frame_index = step.frame_idx
            picture = np.array(frames[frame_index]).astype("float32")
            for position, object_id in enumerate(session.obj_ids):
                mask = masks[position, 0].cpu().numpy().astype(bool)
                colour = np.array(COLOURS[position % len(COLOURS)], dtype="float32")
                picture[mask] = picture[mask] * 0.45 + colour * 0.55
                rows, columns = np.nonzero(mask)
                output.write(json.dumps({
                    "frame": frame_index, "object_id": int(object_id), "name": names.get(int(object_id), ""),
                    "pixels": int(mask.sum()),
                    "share_of_frame": round(float(mask.mean()), 5),
                    "top": int(rows.min()) if rows.size else None,
                    "left": int(columns.min()) if columns.size else None,
                    "bottom": int(rows.max()) if rows.size else None,
                    "right": int(columns.max()) if columns.size else None,
                }) + "\n")
            Image.fromarray(picture.clip(0, 255).astype("uint8")).save(
                os.path.join(args.overlays, f"frame_{frame_index + 1:05d}.jpg"), quality=90)
            if frame_index % 25 == 0:
                print(f"frame {frame_index + 1} of {len(frames)}", flush=True)

    print(f"{len(frames)} frames tracked", flush=True)


if __name__ == "__main__":
    main()
