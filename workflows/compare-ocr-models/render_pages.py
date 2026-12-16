"""Renders the benchmark's pages to images, on a CPU.

Only the pages the chosen checks refer to are rendered, so a run reads as few
pages as the checks need. Each page is written next to a line naming the PDF it
came from, which the later steps use to put every model's reading back where it
belongs. The chosen PDFs and their checks are also copied to the directory the
scorer runs in, so it scores the models on exactly the pages they read.
"""

import argparse
import json
import os
import shutil

import pypdfium2 as pdfium


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", required=True, help="Directory holding the checks and the pdfs folder")
    parser.add_argument("--tests", nargs="+", required=True, help="The check files to read, by name")
    parser.add_argument("--dpi", type=int, required=True)
    parser.add_argument("--limit-pages", type=int, default=0, help="Pages to render; zero renders all of them")
    parser.add_argument("--images", required=True, help="Directory the images are written to")
    parser.add_argument("--output", required=True, help="JSONL file naming every rendered page")
    parser.add_argument("--scoring", required=True, help="Directory the scorer runs in")
    args = parser.parse_args()

    wanted = {}
    for name in args.tests:
        path = os.path.join(args.bench, name)
        if not os.path.isfile(path):
            raise SystemExit(f"No check file at {path}")
        with open(path) as file:
            for line in file:
                check = json.loads(line)
                wanted.setdefault((check["pdf"], int(check.get("page", 1))), 0)
                wanted[(check["pdf"], int(check.get("page", 1)))] += 1
    by_pdf = {}
    for pdf, page in sorted(wanted):
        by_pdf.setdefault(pdf, []).append(page)
    pages = []
    for pdf, pdf_pages in by_pdf.items():
        if args.limit_pages and len(pages) >= args.limit_pages:
            break
        # A PDF is taken whole, since the scorer stops at a page of one of its PDFs that has no checks.
        pages += [(pdf, page) for page in pdf_pages]
    print(f"{len(wanted)} pages in the checks, rendering {len(pages)}", flush=True)

    os.makedirs(args.images, exist_ok=True)
    with open(args.output, "w") as index:
        for pdf, page in pages:
            document = pdfium.PdfDocument(os.path.join(args.bench, "pdfs", pdf))
            picture = document[page - 1].render(scale=args.dpi / 72).to_pil()
            name = f"{pdf.replace('/', '__').rsplit('.', 1)[0]}__pg{page}.png"
            picture.save(os.path.join(args.images, name))
            document.close()
            index.write(json.dumps({"image": name, "pdf": pdf, "page": page, "checks": wanted[(pdf, page)]}) + "\n")
    print(f"{len(pages)} pages rendered at {args.dpi} dpi", flush=True)

    chosen = set(pages)
    kept = 0
    os.makedirs(args.scoring, exist_ok=True)
    for name in args.tests:
        with open(os.path.join(args.bench, name)) as source, open(os.path.join(args.scoring, name), "w") as target:
            for line in source:
                check = json.loads(line)
                if (check["pdf"], int(check.get("page", 1))) in chosen:
                    target.write(line.rstrip("\n") + "\n")
                    kept += 1
    for pdf in sorted({pdf for pdf, _ in pages}):
        copy = os.path.join(args.scoring, "pdfs", pdf)
        os.makedirs(os.path.dirname(copy), exist_ok=True)
        shutil.copyfile(os.path.join(args.bench, "pdfs", pdf), copy)
    print(f"{kept} checks to score against", flush=True)


if __name__ == "__main__":
    main()
