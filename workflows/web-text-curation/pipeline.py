"""Runs one stage of a web-text curation pipeline with datatrove, on a CPU.

  filter      drop documents that fail Gopher's repetition and quality rules or
              C4's line rules; dropped documents are kept apart with the reason
  signatures  compute each kept document's MinHash signature
  buckets     find documents whose signatures share a bucket
  clusters    group those into clusters of near-duplicates
  dedup       keep one document of each cluster

Each stage reads what the stage before it wrote under --work, so each one runs
as its own task.
"""

import argparse
import os

from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.dedup import MinhashDedupBuckets, MinhashDedupCluster, MinhashDedupFilter, MinhashDedupSignature
from datatrove.pipeline.dedup.minhash import MinhashConfig
from datatrove.pipeline.filters import C4QualityFilter, GopherQualityFilter, GopherRepetitionFilter
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.writers import ParquetWriter

MINHASH = MinhashConfig()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["filter", "signatures", "buckets", "clusters", "dedup"])
    p.add_argument("--input", help="Parquet file with id and text columns (filter stage)")
    p.add_argument("--work", required=True, help="Directory the stages share")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    work = args.work

    if args.stage == "filter":
        steps = [
            ParquetReader(os.path.dirname(args.input), glob_pattern=os.path.basename(args.input),
                          text_key="text", id_key="id"),
            GopherRepetitionFilter(exclusion_writer=ParquetWriter(f"{work}/removed/repetition")),
            GopherQualityFilter(exclusion_writer=ParquetWriter(f"{work}/removed/quality")),
            C4QualityFilter(filter_no_terminal_punct=False, exclusion_writer=ParquetWriter(f"{work}/removed/c4")),
            ParquetWriter(f"{work}/filtered"),
        ]
        tasks = 1
    elif args.stage == "signatures":
        steps = [ParquetReader(f"{work}/filtered"),
                 MinhashDedupSignature(output_folder=f"{work}/minhash/signatures", config=MINHASH)]
        tasks = 1
    elif args.stage == "buckets":
        steps = [MinhashDedupBuckets(input_folder=f"{work}/minhash/signatures",
                                     output_folder=f"{work}/minhash/buckets", config=MINHASH)]
        tasks = MINHASH.num_buckets
    elif args.stage == "clusters":
        steps = [MinhashDedupCluster(input_folder=f"{work}/minhash/buckets",
                                     output_folder=f"{work}/minhash/remove_ids", config=MINHASH)]
        tasks = 1
    else:
        steps = [ParquetReader(f"{work}/filtered"),
                 MinhashDedupFilter(input_folder=f"{work}/minhash/remove_ids",
                                    exclusion_writer=ParquetWriter(f"{work}/removed/duplicates")),
                 ParquetWriter(f"{work}/curated")]
        tasks = 1

    LocalPipelineExecutor(pipeline=steps, tasks=tasks, workers=min(tasks, args.workers),
                          logging_dir=f"{work}/logs/{args.stage}").run()


if __name__ == "__main__":
    main()
