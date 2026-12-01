# Tabular classification and regression

Trains a gradient-boosted trees model on a table with scikit-learn, entirely on
CPUs: DuckDB profiles the table and splits it, the model trains on one split,
and a separate task evaluates it on the other. Text columns are used as
categorical features directly, with no encoding step.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Profile every column and the target, split the rows | `swaleio/duckdb` | `cpu-4` |
| Train ([`train.py`](train.py)) | `swaleio/python-3-13` | `cpu-4` |
| Evaluate on the held-out rows ([`evaluate.py`](evaluate.py)) | `swaleio/python-3-13` | `cpu-4` |
| Upload the model, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**What stays one script:** training, which is a single scikit-learn `fit()`.

The default predicts whether a person's income is over $50,000 from census
data, reaching an accuracy of about 0.87 and a ROC AUC of about 0.93. For
regression, run it with `data` set to
`hf://datasets/gvlassis/california_housing/data/train-00000-of-00001.parquet`,
`target` to `MedHouseVal` and `task` to `regression`, which predicts house
values with an R² of about 0.85.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `data` | `scikit-learn/adult-census-income` | CSV or Parquet file of the table, as a DuckDB path. |
| `target` | `income` | Column to predict. |
| `task` | `classification` | `classification` or `regression`. |
| `test_percent` | `20` | Percentage of rows held out. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hub model repo to upload the model to. |

The upload reads the secret `hf_token`.

## Output

`model/model.joblib` and `model/features.json` on the workspace, the scores in
`metrics.json`, and each held-out row's prediction in `predictions.parquet`.
A `joblib` file runs code when it is loaded: load only models you trust.

## Licenses

- Datasets: [scikit-learn/adult-census-income](https://huggingface.co/datasets/scikit-learn/adult-census-income), CC0-1.0, and, for regression, [gvlassis/california_housing](https://huggingface.co/datasets/gvlassis/california_housing), MIT.
- Packages the steps install: scikit-learn, pandas, SciPy, joblib and threadpoolctl (BSD-3-Clause), PyArrow (Apache-2.0) and narwhals (MIT), with NumPy (BSD-3-Clause).
