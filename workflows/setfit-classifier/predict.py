"""Predicts a label for every eval text with a trained SetFit classifier, on a GPU.

Writes the true and predicted label numbers to Parquet; scoring them needs no GPU.
"""

import argparse

import pyarrow as pa
import pyarrow.parquet as pq
from setfit import SetFitModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Directory of the trained classifier")
    p.add_argument("--eval", required=True, help="Parquet file with text and label columns")
    p.add_argument("--output", required=True, help="Parquet file the predictions are written to")
    args = p.parse_args()

    model = SetFitModel.from_pretrained(args.model).to("cuda")
    rows = pq.read_table(args.eval).to_pydict()
    names = [str(name) for name in model.predict(rows["text"], batch_size=64)]
    index = {label: i for i, label in enumerate(model.labels)}
    pq.write_table(pa.table({"label": rows["label"], "prediction": [index[n] for n in names]}), args.output)
    print(f"predicted {len(names)} texts")


if __name__ == "__main__":
    main()
