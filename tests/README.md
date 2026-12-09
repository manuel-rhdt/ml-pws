# Tests

```bash
pip install -e ".[dev]"
pytest                 # fast suite (~1-2 min), the default
pytest -m slow         # neural-estimator benchmarks (minutes)
./tests/test_neurons_scripts.sh   # end-to-end neuron pipeline; needs the dataset
```

## What is here

| file | what it checks | speed |
|---|---|---|
| `test_pws_gaussian.py` | PWS recovers the **analytic** MI of a linear-Gaussian channel | fast |
| `test_figures.py` | both paper figures rebuild from committed results; figure 1 is deterministic and fails loudly on missing inputs | fast |
| `test_remote.py` | publish/fetch of the non-git files: hash and size checks, no partial files, no overwrite of published data; one test runs the real `s3://` path against a local moto server | fast (needs `.[remote,dev]`) |
| `test_reproducibility.py` | the published data reproduces recorded results: a dataset regenerates from its seed, and the published checkpoints reproduce the recorded DoE estimates, the published rate CSVs rebuild `models.duckdb`, and the data-study figure builds from the published rate CSVs | `repro`, downloads from the bucket (~1 min) |
| `test_gaussian_mi.py` | MINE / SMILE / InfoNCE land near the analytic MI | `slow` |
| `test_neurons_scripts.sh` | `make_config.py` → `train_models.py` → `ingest_models.py` run end to end | slow, needs data |

`test_pws_gaussian.py` is the load-bearing one: it is the only test that checks an
estimate against a value known in closed form, rather than checking that code runs.

## Marks

`repro` is deselected by default as well: it downloads data from the bucket (`make pull-data`
fetches what is missing). Run it with `pytest -m repro`.

`slow` is deselected by default (see `addopts` in `pyproject.toml`) because those tests
train neural estimators. CI runs the fast suite on every push and the slow suite on
demand.

## The shell smoke test

`test_neurons_scripts.sh` is not collected by pytest — it drives command-line entry
points and writes to `tests/smoke_test_output/`, which is cleaned on each run.

It requires the neuron dataset at `data/barmovie0113extended.data`, relative to the
repository root (run the script from there). `estimate_pws.py` is deliberately not
covered: it needs `pws_cutoff` in the training config and a `best.ckpt` symlink that
`train_models.py` does not create.

Reduced parameters versus production:

| | test | production |
|---|---|---|
| epochs | 5 | 50 |
| hidden size | 8 | 20–256 |
| neurons | 1 | 50 |
