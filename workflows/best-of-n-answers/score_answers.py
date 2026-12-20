"""Scores every answer with a reward model, on a GPU.

A reward model reads a question with one answer to it and returns a single
number: how good an answer it judges that to be. Every sampled answer goes
through it, so the run can later keep the one it scored highest. Scoring is the
one step of the workflow that stays a single script: it holds the model on one
GPU and works through the answers.
"""

import argparse
import json

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="The reward model")
    parser.add_argument("--questions", required=True, help="Parquet file of the questions")
    parser.add_argument("--answers", required=True, help="JSONL file the generation step wrote")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--output", required=True, help="JSONL file of one score per answer")
    args = parser.parse_args()

    questions = {row["question_id"]: row["question"]
                 for row in pq.read_table(args.questions, columns=["question_id", "question"]).to_pylist()}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, dtype=torch.bfloat16, num_labels=1).to("cuda").eval()

    written = 0
    with open(args.answers) as answers, open(args.output, "w") as output, torch.no_grad():
        for line in answers:
            row = json.loads(line)
            question_id = row["custom_id"]
            question = questions[question_id]
            for sample, choice in enumerate(row["response"]["body"]["choices"]):
                answer = choice["message"]["content"] or ""
                conversation = [{"role": "user", "content": question},
                                {"role": "assistant", "content": answer}]
                text = tokenizer.apply_chat_template(conversation, tokenize=False)
                tokens = tokenizer(text, return_tensors="pt", truncation=True,
                                   max_length=args.max_length).to("cuda")
                reward = model(**tokens).logits[0, 0].item()
                output.write(json.dumps({"question_id": question_id, "sample": sample,
                                         "answer": answer, "reward": round(reward, 4)}) + "\n")
                written += 1
            output.flush()
            if written % 200 == 0:
                print(f"{written} answers scored", flush=True)

    print(f"{written} answers scored in all", flush=True)


if __name__ == "__main__":
    main()
