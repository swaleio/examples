"""Predicts the structure of each protein in one shard with ESMFold, on a GPU.

The folding loop is the one step of the workflow that stays a single script: it
holds the model on one GPU and writes each structure, with its confidence, as
soon as it is predicted.
"""

import argparse
import json
import os

import torch
from transformers import EsmForProteinFolding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--proteins", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--structures", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.proteins) as file:
        proteins = [json.loads(line) for line in file]
    mine = [p for index, p in enumerate(proteins) if index % args.shards == args.shard]
    print(f"Shard {args.shard}: {len(mine)} of {len(proteins)} proteins", flush=True)

    model = EsmForProteinFolding.from_pretrained(args.model).to("cuda").eval()
    # The language model runs in half precision and the folding trunk in chunks, the
    # pairing the model card recommends to fold longer sequences in less memory.
    model.esm = model.esm.half()
    model.trunk.set_chunk_size(args.chunk_size)

    os.makedirs(args.structures, exist_ok=True)
    with open(args.output, "w") as output, torch.no_grad():
        for protein in mine:
            folded = model.infer(protein["sequence"])
            # The model scores its own confidence per residue and per atom, from 0 to 1.
            # A structure file carries that score from 0 to 100 in its B-factor column,
            # which is the scale viewers color by, so it is scaled before being written.
            folded["plddt"] = folded.plddt * 100
            with open(os.path.join(args.structures, f"{protein['id']}.pdb"), "w") as structure:
                structure.write(model.output_to_pdb(folded)[0])
            # Column 1 is the alpha carbon, the atom every residue has.
            confidence = float(folded.plddt[0, :, 1].mean())
            output.write(json.dumps({"id": protein["id"], "name": protein["name"],
                                     "length": len(protein["sequence"]),
                                     "plddt": round(confidence, 2),
                                     "ptm": round(float(folded.ptm), 4)}) + "\n")
            output.flush()
            print(f"{protein['id']}: {len(protein['sequence'])} residues, pLDDT {confidence:.1f}", flush=True)


if __name__ == "__main__":
    main()
