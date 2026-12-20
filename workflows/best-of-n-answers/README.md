# Keep the best of several answers

Asks a model the same question several times and keeps the answer another model
scores highest. The run then measures whether that was worth doing: it compares
taking the first answer, taking the most common final number, and taking the
best-scored one, at several sample counts, so the gain can be read against what
the extra answers cost.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Fetch the chat model, and the reward model, in parallel | `swaleio/hf-download` | `cpu-4` |
| Write the questions and the requests | `swaleio/duckdb` | `cpu-4` |
| Answer every question several times | `swaleio/vllm-batch` | `a100-1` |
| Score every answer ([`score_answers.py`](score_answers.py)) | `swaleio/transformers` | `a100-1` |
| Measure what keeping the best is worth, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** the scoring, which holds the reward model on one GPU
and reads every question with every answer to it.

**One request, several answers.** The generation step asks for `samples`
answers per question in a single request, so the model keeps the question in
memory once and the engine batches the rest. The answers only differ because
the temperature is above zero.

**The three ways to end with one answer**, measured over the same answers:

- the first answer, which is what asking once gives;
- the most common final number, a vote that needs no second model;
- the best-scored answer, which is what the reward model is for.

Each is measured at every count in `keep`, over the first that many answers, so
one run shows how the three move as the sample count rises. The summary also
gives the mean score of right and wrong answers, which says whether the reward
model can tell them apart at all on this kind of question.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `model` | `Qwen/Qwen2.5-1.5B-Instruct` | Chat model that answers. |
| `reward_model` | `Skywork/Skywork-Reward-V2-Qwen3-1.7B` | Reward model that scores the answers. |
| `questions` | the test split of `openai/gsm8k` | Parquet file or glob, as a DuckDB path. |
| `question_column`, `answer_column` | `question`, `answer` | The columns holding each question and its worked answer. |
| `limit` | `200` | Questions to answer. |
| `samples` | `16` | Answers sampled per question. |
| `keep` | `["1", "4", "16"]` | How many answers each measurement looks at. |
| `temperature` | `0.8` | Sampling temperature. |
| `max_tokens` | `512` | Longest answer. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the answers to, as `data/train.parquet`. |

The downloads and the upload read the secret `hf_token`.

## Output

`answers.parquet` on the workspace: every answer with its score, the final
number it gave and whether that was right. The three ways, at each count, are
in the last step's log.

## Licenses of the defaults

- Chat model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache-2.0.
- Reward model: [Skywork/Skywork-Reward-V2-Qwen3-1.7B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B), Apache-2.0.
- Questions: [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), MIT.
