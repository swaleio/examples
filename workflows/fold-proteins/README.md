# Fold proteins and rank them by confidence

Predicts the three-dimensional structure of every protein in a FASTA file with
ESMFold, which folds a sequence on its own, with no alignment step and no
database to install. The proteins are split into shards that fold on separate
GPUs at the same time, each writing a PDB file per protein, and a last step
ranks them by the model's own confidence in what it predicted.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the model | `swaleio/hf-download` | `cpu-4` |
| Fetch the FASTA file | `swaleio/http-request` | `cpu-4` |
| Read the FASTA file, keep the sequences to fold | `swaleio/python-3-13` | `cpu-4` |
| For each shard: fold its proteins ([`fold.py`](fold.py)) | `swaleio/transformers` | `a100-1` each |
| Rank the structures by confidence, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the folding loop over a shard's proteins, which
holds the model on one GPU and writes each structure as soon as it is
predicted.

The ranking step reports pLDDT, the model's confidence in each residue's
position, averaged over the protein and shown from 0 to 100, and pTM, its
confidence in the shape as a whole. It counts the proteins at 90 and above,
between 70 and 90, and below 70, which is the usual way to read pLDDT, and
lists the five highest and the five lowest. A low score often marks a protein
that has no fixed shape on its own rather than a mistake.

Memory grows with the square of the sequence length, so `max_residues` leaves
out anything longer, and `chunk_size` trades speed for memory.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `biohub/esmfold_v1` | Folding model on the Hugging Face Hub. |
| `fasta_url` | reviewed *E. coli* K-12 proteins of 60 to 140 residues, from UniProt | URL of the FASTA file. |
| `max_residues` | `400` | Longest sequence to fold. |
| `limit` | `32` | Number of proteins to fold. |
| `shards` | `["0", "1"]` | One folding task per element. |
| `chunk_size` | `64` | Chunk size the folding trunk works in. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the ranking to, as `data/train.parquet`. |

The download and the upload read the secret `hf_token`.

## Output

On the workspace: one PDB file per protein in `structures/`, named after its
accession, and `ranking.parquet` with each protein's identifier, name, length,
pLDDT and pTM, most confident first.

## Licenses of the defaults

- Model: [biohub/esmfold_v1](https://huggingface.co/biohub/esmfold_v1), MIT.
- Sequences: [UniProtKB](https://www.uniprot.org), CC BY 4.0.
