# Train candidates and keep the best model between runs

Keeps the best model a project has produced so far in a Swale repository, under
the tag `best`, and improves on it one run at a time. Every run trains a
candidate per learning rate, scores each on the held-out rows, and scores the
saved model on those same rows rather than trusting the score it was saved
with. The saved model is replaced only when this run's best beats it by
`margin`, and the winner is also kept under a tag of its own run.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Pull the saved model, or nothing on the first run | `swaleio/swale-pull` | `cpu-4` |
| Split the rows, the same way on every run | `swaleio/duckdb` | `cpu-4` |
| For each learning rate: train a candidate and score it ([`train_candidate.py`](train_candidate.py)) | `swaleio/python-3-13` | `cpu-4` each |
| Compare with the saved model and pick the winner ([`compare.py`](compare.py)) | `swaleio/python-3-13` | `cpu-4` |
| Replace the saved model, and keep a copy under this run's tag | `swaleio/swale-push` | `cpu-4` |

**What stays one script:** training a candidate, which is a single scikit-learn
`fit()` and the scoring that follows it.

**The first run has nothing to pull.** The pull task is told that a missing tag
is expected, so it succeeds and writes nothing, and the comparison then saves
this run's best model as the first one. Every later run finds it there. A
refused token, a missing project and every other failure still fail the run.

Which rows are held out follows a hash of each row's position, so every run
holds out the same rows and the scores can be compared. The comparison step
exports its decision, and the push happens only when that decision says so.

Run it again with other learning rates, or against a larger table, and the
saved model only ever moves forward.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `repository` | `income-model` | Swale repository in the run's project that keeps the best model. |
| `data` | `hf://datasets/scikit-learn/adult-census-income/adult.csv` | CSV or Parquet file of the table, as a DuckDB path. |
| `target` | `income` | Column to predict; this workflow predicts classes, not numbers. |
| `test_percent` | `20` | Percentage of rows held out. |
| `learning_rates` | `["0.03", "0.06", "0.12"]` | One training task per element. |
| `max_iterations` | `300` | Largest number of boosting iterations per candidate. |
| `metric` | `roc_auc` | Metric that decides: `roc_auc`, `accuracy` or `macro_f1`. |
| `margin` | `0.002` | How much better this run's best must be to replace the saved model. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |

The pull and the push use the run's own account and project with the workflow
run token, so they need no secret of yours.

## Output

In the Swale repository: the winning model under `best`, replaced only when it
wins, and the same files under `run-<the run's id>`. On the workspace: every
candidate in `candidates/`, the winner in `winner/`, and the comparison in the
compare step's log. A `joblib` file runs code when it is loaded: load only
models you trust.

## Licenses of the defaults

- Dataset: [scikit-learn/adult-census-income](https://huggingface.co/datasets/scikit-learn/adult-census-income), CC0-1.0.
- Packages the steps install: scikit-learn, pandas and joblib (BSD-3-Clause), PyArrow (Apache-2.0), with NumPy and SciPy (BSD-3-Clause).
