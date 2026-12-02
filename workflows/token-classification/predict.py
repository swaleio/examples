"""Tags every word of the eval split with the fine-tuned model, on a GPU.

Each word takes the prediction of its first sub-word token, so the predicted
tags line up with the gold tags word by word. Writes one JSON line per sentence.
"""

import argparse
import json

import torch
from datasets import load_from_disk
from transformers import AutoModelForTokenClassification, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of the fine-tuned model")
    p.add_argument("--data", required=True, help="Directory of the tokenized eval split")
    p.add_argument("--output", required=True, help="JSON Lines file the gold and predicted tags are written to")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model).cuda().eval()
    id2label = model.config.id2label
    sentences = load_from_disk(args.data)
    with open(args.output, "w") as out, torch.no_grad():
        for sentence in sentences:
            ids = torch.tensor([sentence["input_ids"]]).cuda()
            predicted = model(input_ids=ids).logits[0].argmax(-1).tolist()
            gold, guess = [], []
            for label, prediction in zip(sentence["labels"], predicted):
                if label != -100:
                    gold.append(id2label[label])
                    guess.append(id2label[prediction])
            out.write(json.dumps({"gold": gold, "predicted": guess}) + "\n")
    print(f"tagged {len(sentences)} sentences")


if __name__ == "__main__":
    main()
