"""Writes one model's readings where the benchmark's scorer looks for them, on a CPU.

The scorer expects a folder per model, holding one Markdown file per page under
the same name as the PDF it came from. This turns the generation step's output
into exactly that.
"""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", required=True, help="JSONL file naming every rendered page")
    parser.add_argument("--readings", required=True, help="JSONL file the generation step wrote")
    parser.add_argument("--output", required=True, help="Directory for this model's Markdown")
    args = parser.parse_args()

    with open(args.pages) as file:
        pages = {row["image"].rsplit(".", 1)[0]: row for row in map(json.loads, file)}

    written, empty = 0, 0
    with open(args.readings) as file:
        for line in file:
            row = json.loads(line)
            page = pages.get(row["custom_id"])
            if page is None:
                raise SystemExit(f"The readings name {row['custom_id']}, which is not a rendered page")
            text = (row["response"]["body"]["choices"][0]["message"]["content"] or "").strip()
            empty += not text
            # The scorer reads <pdf without .pdf>_pg<page>_repeat1.md under the model's folder.
            target = os.path.join(args.output, f"{page['pdf'].rsplit('.', 1)[0]}_pg{page['page']}_repeat1.md")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w") as markdown:
                markdown.write(text + "\n")
            written += 1

    print(f"{written} pages written to {args.output}" + (f", {empty} of them empty" if empty else ""))


if __name__ == "__main__":
    main()
