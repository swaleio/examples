# Fine-tune a vision-language model

Teaches a small vision-language model to answer a question about images, here
which disease a bean leaf shows, with TRL's supervised fine-tuning. Then the
base model and the fine-tuned model both answer the held-out images through
vLLM, held to the label names, and their accuracy is compared.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the base model | `swaleio/hf-download` | `cpu-4` |
| Copy the image splits | `swaleio/duckdb` | `cpu-4` |
| Turn each image and its label into a prompt and an answer ([`prepare.py`](prepare.py)) | `swaleio/python-3-13` | `cpu-4` |
| Write the training config | `swaleio/bash` | `cpu-4` |
| Fine-tune | `swaleio/trl-sft` | `a100-1` |
| Write the eval requests, with each image inline | `swaleio/duckdb` | `cpu-4` |
| Answer with the base model, and with the fine-tuned model | `swaleio/vllm-batch` | `a100-1` each |
| Compare accuracy | `swaleio/duckdb` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

Every step is its own task; training uses the `trl-sft` definition, which
trains vision-language models when the data holds images. The base model
answers while the other one trains.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `HuggingFaceTB/SmolVLM-256M-Instruct` | Vision-language model to fine-tune; all of its weights are trained. |
| `train_data`, `eval_data` | the train and test splits of `AI-Lab-Makerere/beans` | Parquet files or globs with a Hugging Face Image column and a label column, as DuckDB paths. |
| `labels` | `angular_leaf_spot,bean_rust,healthy` | Label names in label-number order. |
| `question` | a question about the leaf | What is asked about every image. |
| `epochs` | `3` | Training epochs. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face model repo to upload the model to. |

The download, the training and the upload read the secret `hf_token`.

## Output

The fine-tuned model in `model/` on the workspace, both models' answers in
`answers-base.jsonl` and `answers-tuned.jsonl`, and the comparison in the last
task's log.

## Licenses

- Model: [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), Apache-2.0.
- Dataset: [AI-Lab-Makerere/beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans), MIT.
- Packages the prepare step installs: Datasets, the Hugging Face Hub client and PyArrow (Apache-2.0) and Pillow (MIT-CMU).
