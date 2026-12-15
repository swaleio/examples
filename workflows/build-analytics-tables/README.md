# Build analytics tables with dbt on DuckDB

Turns raw CSV files into the tables a dashboard would read, with dbt. Three
staging views tidy the raw files, two tables join them into orders and
customers, and the project's tests run in the same step, so a run that breaks a
rule fails instead of publishing a wrong table. The database is a DuckDB file
on the workspace, and a last step reads it back and writes Parquet.

| Step | Task definition | Compute |
|------|-----------------|---------|
| Fetch this repository's scripts at `examples_ref` | `swaleio/git-clone` | `cpu-4` |
| Build the models and run the tests | `swaleio/python-3-13` | `cpu-4` |
| Report what was built, write Parquet | `swaleio/duckdb` | `cpu-4` |
| Upload to the Hugging Face Hub, when `hub_repo` is set | `swaleio/hf-upload` | `cpu-4` |

**The project is in this repository**, under
[`project/`](project): the models, the sources and the tests. `dbt build`
runs a model and the tests that cover it together, in dependency order, so the
step's log reads as the build did.

The raw files are read straight from their URLs by DuckDB, with no load step:
the sources name `read_csv_auto` on `raw_url`, which an input can point
elsewhere, at any three CSV files with the same columns.

dbt writes its own artifacts to the task's private scratch, so the cloned
project stays as it was and nothing of dbt's internals lands on the shared
workspace.

The whole job runs on CPUs.

## Inputs

| Input | Default | Description |
|-------|---------|-------------|
| `raw_url` | dbt Labs' sample CSVs, at a fixed commit | Where `raw_customers.csv`, `raw_orders.csv` and `raw_payments.csv` are read from. |
| `select` | empty | Which models to build, in dbt's selector syntax; empty builds them all. |
| `examples_ref` | `main` | Branch, tag or full commit SHA of this repository whose scripts run. |
| `hub_repo` | empty | Hugging Face dataset repo to upload the customers table to, as `data/train.parquet`. |

The upload reads the secret `hf_token`.

## Output

`analytics.duckdb` on the workspace, holding `stg_customers`, `stg_orders` and
`stg_payments` as views and `orders` and `customers` as tables, plus
`customers.parquet` and `orders.parquet` beside it. The report step's log has
the row counts, the orders by status and the customers who ordered most.

## Licenses of the defaults

- CSV files: [dbt-labs/jaffle_shop_duckdb](https://github.com/dbt-labs/jaffle_shop_duckdb), Apache-2.0.
- Package the build step installs: dbt-duckdb, with dbt-core (Apache-2.0) and DuckDB (MIT).
