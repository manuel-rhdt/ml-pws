# ML-PWS: Machine Learning Path Weight Sampling

[![arXiv](https://img.shields.io/badge/arXiv-2508.16509-black)](https://arxiv.org/abs/2508.16509)
[![tests](https://github.com/manuel-rhdt/ml-pws/actions/workflows/tests.yml/badge.svg)](https://github.com/manuel-rhdt/ml-pws/actions/workflows/tests.yml)
[![reproducibility](https://github.com/manuel-rhdt/ml-pws/actions/workflows/reproducibility.yml/badge.svg)](https://github.com/manuel-rhdt/ml-pws/actions/workflows/reproducibility.yml)

Code and results accompanying **[ML-PWS: Estimating the Mutual Information Between
Experimental Time Series Using Neural Networks](https://arxiv.org/abs/2508.16509)**
(arXiv:2508.16509), by Manuel Reinhardt, Gašper Tkačik, and Pieter Rein ten Wolde.

For a system driven by a time-varying signal, the canonical measure of information
transmission is the rate `R(S;X)`, defined as the asymptotic rate at which the mutual
information between input and output *trajectories* grows with trajectory duration
`T = n·δt`:

```
R(S;X) = lim (n→∞)  I(S_1:n ; X_1:n) / (n·δt)
```

Obtaining the rate therefore means computing a mutual information between trajectories,
whose dimensionality grows with both the number of time steps. Conventional MI estimators perform poorly in this regime: histogram and
kernel-density methods need a number of samples that grows exponentially with dimension,
and k-nearest-neighbour estimators, while better behaved, acquire uncontrolled biases as
dimensionality increases.

Path Weight Sampling (PWS) computes the same quantity by a different Monte Carlo route.
Instead of estimating distributions from samples, it uses a stochastic model to directly evaluate
the path likelihood `P(x|s)` of individual trajectories and averages those likelihoods in
trajectory space, which yields the path mutual information without approximation. 
However, this technique longer works from data alone: PWS requires an accurate mechanistic
model of the system, and for many biological and other complex systems no such model is
available.

ML-PWS lifts that requirement by learning the model from the data. An autoregressive neural
network is trained on the recorded trajectories to give the path likelihood `Q(x|s)`, and
PWS is then applied to that learned model. Crucially, as in PWS, the marginal `Q(x)` is not a second
fitted distribution but the exact Monte Carlo marginalisation of `Q(x|s)` over the input
distribution `P(s)`. As we show in the paper the resulting estimate is a **rigorous lower bound** on
the information rate. The bound tightens as the generative model improves and becomes exact
when `Q(x|s) = P(x|s)`.

This assumes `P(s)` is known, i.e. that the stimulus is controlled or characterised by the
experimenter. In systems without feedback `P(x|s)` is a property of the system rather than
of the stimulus statistics, so the learned model can also be driven with input
distributions that were never measured — which is what allows a channel-capacity estimate
without retraining. That prediction is not itself a bound, but testing it experimentally
yields a new dataset from which a strict bound follows.

The paper is the reference for the method; this repository is the reference for the numbers
in it.

---

## Reproducing the figures

| | what it does | cost |
|---|---|---|
| **Rebuild figures** | replots the committed results | ~12 s, laptop |
| **Recompute results** | retrains every model and re-estimates every MI | many hours, HPC cluster |

Everything a figure needs is committed, so the first tier works from a clean clone:

```bash
git clone https://github.com/manuel-rhdt/ml-pws.git && cd ml-pws
uv sync && uv pip install -e .     # or: conda env create -f environment.yml
make figures                       # -> reports/figures/ml_pws_fig_1.*, figure2.*
pytest                             # ~1-2 min
```

### Reproduction map

`make figures` builds the two main figures. The rest are supplementary analyses.

**Rule: a figure is built only from files in the repository.** Its inputs are text results
committed under `experiments/` (JSON or CSV), the experimental data file, and
`models.duckdb`, a committed cache of the neuron training logs². Generated datasets and
checkpoints are used to *compute* results, not to plot them. The inputs column lists everything
each output reads; the one exception, the neuron table, is marked.

| output | target | script | inputs |
|---|---|---|---|
| `reports/figures/ml_pws_fig_1.*` | `make figures` | `scripts/figure1.py` | `experiments/{nonlinear_model,seeds,budget,feedforward_critic_b256}/`, `experiments/latent_factor_rank{0,1}/`, `reports/figures/ml-pws-diagram.{png,pdf}` (vector panel (a) needs `pypdf`) |
| `reports/figures/figure2.*` | `make figure2` | `scripts/neurons/figure2.py` | `models.duckdb`², `data/barmovie0113extended.data`, `experiments/neurons/joint_neurons/version_22/{channel_capacity_grid/,pws_convergence.json,pws_generative_convergence_T400_warmup50.json}`, `experiments/neurons/neuron_*/version_0/pws_convergence.json` |
| `reports/figures/mixed_factor_estimates_vs_rank.*` | see script docstring (needs rhdt-mpl via `uv run --with`) | `scripts/mixed_factor_figure.py` | `experiments/mixed_factor/estimates_vs_rank.json` |
| `reports/figures/neurons/pws_convergence_v22.pdf` | `make neurons-pws-convergence-figure` | `scripts/neurons/pws_convergence_figure.py` | `experiments/neurons/joint_neurons/version_22/pws_convergence.json` |
| `reports/figures/neurons/pws_convergence_generative_expstim_v22.pdf` | `make neurons-pws-convergence-generative-figure` | `scripts/neurons/pws_convergence_figure.py` | `experiments/neurons/joint_neurons/version_22/pws_generative_convergence_expstim.json` |
| `reports/figures/neurons/pws_convergence_neuron_<id>.pdf` | `make neurons-pws-convergence-singles-figure` | `scripts/neurons/pws_convergence_figure.py` | `experiments/neurons/neuron_<id>/version_0/pws_convergence.json` |
| `reports/figures/neurons/channel_capacity_grid_heatmap_v22.pdf` | `make neurons-channel-capacity-grid-figure` | `scripts/neurons/channel_capacity_grid_figure.py` | `experiments/neurons/joint_neurons/version_22/channel_capacity_grid/` |
| `reports/figures/neurons/poisson_assumption.pdf` | `make neurons-poisson-figure` | `scripts/neurons/poisson_assumption_figure.py` | `data/barmovie0113extended.data` |
| `reports/figures/neurons/rates_histogram.png`, `correlation_scatter/`, `neuron_<id>.png` | `make reports/figures/neurons/rates_histogram.png` | `scripts/neurons/neuron_figures.py` | `models.duckdb`², `data/barmovie0113extended.data` |
| `reports/tables/neuron_table.tex` | `make neurons-table` | `scripts/neurons/neuron_table.py` | `models.duckdb`², `experiments/neurons/config.json`, **checkpoints**¹ |
| `reports/figures/data_study.*` | `make neurons-data-study-figure` | `scripts/neurons/data_study_figure.py` | `experiments/neurons_data_study/config.json`, `experiments/neurons_data_study/*/version_0/metrics.csv`, `experiments/neurons_data_study/*/version_0/rates/epoch=*.csv`³ |
| `reports/figures/neurons/pws_convergence_generative_capacity_v22.pdf` | `make neurons-pws-convergence-capacity-figure` | `scripts/neurons/pws_convergence_figure.py` | `experiments/neurons/joint_neurons/version_22/pws_generative_convergence_grid_optimum.json` |

¹ The table evaluates each model, so it needs the checkpoints in the data bucket (`make pull-data`).

² `models.duckdb` is a cache, not a source: `make neuron-rates`, then
`rm models.duckdb && make models.duckdb` rebuilds it from the published training logs, and CI
checks that the rebuild equals the committed file.

³ The figure reads only the experiment PSTH of each run, which is the same at every epoch, so
one CSV per run is published (the latest epoch, 100 files): `make data-study-rates` fetches and
unpacks them. Without them `data_study_figure.py` fails and names this target
(`--allow-missing` plots the runs that are there).

A missing input is a hard error that names the file. If `make figures` succeeds, the
figure is complete; it will not quietly drop a curve.

### Recomputing from scratch

The synthetic-benchmark datasets are generated, not committed:

```bash
make data                                  # HDF5 inputs for Figure 1 (minutes)
make nonlinear-mi nonlinear-mi-contrastive # MI sweeps  (cluster; hours-days)
make latent-factor-mi                      # training-data sweep (cluster)
```

The neuron pipeline runs on an OpenPBS/MPI cluster. The `pbs-*` targets are **AMOLF
infrastructure examples** and must be adapted elsewhere; `scripts/neurons/pbs_submit.sh`
is the submission wrapper.

```bash
make pbs-neurons-train              # train 50 single-neuron models + joint models
make models.duckdb                  # ingest training logs into the results database
make pbs-neurons-pws-convergence    # PWS with an M sweep for 1/M -> 0 extrapolation
make pbs-channel-capacity-grid      # channel-capacity grid over (zeta, f0)
```

The joint model reported in the paper is **`joint_neurons` version 22** — hidden size 256, dropout
0.2. Its run directory is
[`experiments/neurons/joint_neurons/version_22/`](experiments/neurons/joint_neurons/version_22/),
holding the training log, the PWS convergence sweep, the channel-capacity grid, and a
[`run_metadata.json`](experiments/neurons/joint_neurons/version_22/run_metadata.json)
recording the neuron indices, hyperparameters, and git commit of the run.

---

### Recurrent critic (SI figures)

`reports/figures/si_recurrent_critic.*` compares the contrastive estimators with a recurrent
(LSTM) critic against the feed-forward one, both trained with batch size 256 and the same
checkpoint rule (feed-forward results: `experiments/feedforward_critic_b256/`); `si_smile_clip.*` evaluates the same SMILE models
at several clip values. Result files are in `experiments/recurrent_critic/` (and
`experiments/budget/` for the latent-factor runs with train = val = test = N).

```bash
make si-recurrent-figures                    # redraw both from the results in git
make pull-data PULL='data/nonlinear_model data/latent_factor_budget experiments/recurrent_critic/checkpoints experiments/feedforward_critic_b256/checkpoints'
make smile-clip-scores                       # re-evaluate the SMILE checkpoints at each tau
PYTHONPATH=.:scripts python scripts/check_recurrent_checkpoints.py   # every checkpoint reproduces its recorded value
PYTHONPATH=.:scripts python scripts/check_recurrent_checkpoints.py --critic feedforward
```

Training one run, e.g. SMILE on 2000 latent-factor samples with seed 3:

```bash
PYTHONPATH=. python scripts/recurrent_critic.py run latent latent_factor_N2000 SMILE 3
PYTHONPATH=. python scripts/recurrent_critic.py run --critic feedforward latent latent_factor_N2000 SMILE 3
```

All feed-forward runs, the nonlinear runs and the latent-factor runs up to N = 1000 were
trained on CPUs. The larger
recurrent ones were trained on [Modal](https://modal.com) L40S GPUs with
`modal run --detach scripts/modal_recurrent_critic.py --sizes 2000,5000,10000`
(`--estimators` selects which). Both use torch 2.10.0; retraining gives statistically
equivalent, not bit-identical, results. The datasets regenerate bit-identically with
`make latent-budget-data`.

## Data

`data/barmovie0113extended.data` (9.5 MB, MATLAB format) holds recordings from
**salamander retinal ganglion cells** responding to a dark horizontal bar moving
stochastically in the vertical direction, from **Marre et al. (2015)**. Spike trains of 50
neurons are used. The stimulus is an underdamped particle in a harmonic well, so the input
distribution `P(s)` is known in closed form — which is what makes the lower bound above
applicable to this dataset.

The data is redistributed here for reproducibility; the original authors hold the rights to
it, and work that uses it should cite them, not this repository.

Analysis parameters live in `ml_pws/data/neuron_dataset.py`: 0.1 ms raw resolution, 10 ms
bins, 4 s training intervals with 50% overlap, 15% held out for model selection. The
non-repeating parts of the recordings are used for training and the ML-PWS estimate; the
stimulus-repeat trials are reserved for validation.

### What is not in the repository

Deliberately excluded, with the consequence spelled out:

| excluded | why | consequence |
|---|---|---|
| model checkpoints (`*.ckpt`, 600+ files) | ~2.5 GB | the 85 behind the reported results are in the data bucket (`make pull-data`, below); `neurons-table` and any target that re-runs another model need a retrain |
| per-epoch rate CSVs (`experiments/neurons/*/version_*/rates/epoch=*.csv`, 802 files, 1.3 GB) | superseded by `models.duckdb` | published as one 52 MB archive: `make neuron-rates`, then `rm models.duckdb && make models.duckdb` rebuilds the database |
| generated datasets (`data/**/*.h5`) | regenerable | run `make data`, or `make pull-data` for the published copies |

`make data-deps` lists every data file the targets use, and `make non-git-deps` only those git
does not track (generated datasets and checkpoints); both show whether each file is present on
the machine you run them on.

#### Shared copy of the non-git files

The 79 generated datasets, the 85 checkpoints behind the reported results and the archives of
rate CSVs (the neuron training logs and the data study; 681 MB) are in a
public Backblaze B2 bucket (`s3://rhdt-research-data/ml-pws/v1`), described by
`data-manifest.json`: the remote URI, its endpoint and the sha256 and size of every file. `ml_pws/data/remote.py` does the transfer with
[fsspec](https://filesystem-spec.readthedocs.io/) and s3fs, the stack pandas, dask and xarray
use. Install it with `pip install -e ".[remote]"`.

```bash
make pull-data                    # fetch what is missing or corrupt; correct files are kept
make pull-data PULL=data/mixed_factor    # only these paths (globs or directory prefixes)
make verify-data                  # offline check of local files against the manifest
```

Every download is checked against its sha256 before it replaces anything, so an interrupted
or tampered transfer never leaves a partial file where an experiment reads it. Reading a public
bucket needs no credentials. Publishing does (`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`;
for Backblaze the application key id and key) and refuses to change a file that is already
published, so a new version goes under a new prefix:

```bash
ML_PWS_DATA_REMOTE=s3://BUCKET/ml-pws/v1 \
ML_PWS_DATA_ENDPOINT=https://s3.REGION.backblazeb2.com \
  make push-data                  # upload what is present here; then commit data-manifest.json
```

From Python, `ml_pws.data.remote.ensure_local(path)` fetches a single file on demand.

CI checks that the published data reproduces the recorded results
(`.github/workflows/reproducibility.yml`; locally `pytest -m repro`). A generated dataset
must regenerate from its seed, the published checkpoints must reproduce the recorded
DoE estimates of the mixed-factor figure (`scripts/check_reproduction.py`) to 1e-3 nats, and
the published rate CSVs must rebuild `models.duckdb` exactly, and the data-study figure must
build from its published rate CSVs.
A manually triggered job downloads every file in the bucket and verifies its sha256. The
particle-filter estimates are Monte Carlo averages and are not compared.

`models.duckdb` (7.9 MB) is the archival form of the training logs. It stores per-neuron
correlations for **every** logged epoch of **every** run.

---

## Installation

**uv** (exact versions, from the committed lockfile):

```bash
uv sync
uv pip install -e .
```

**conda**:

```bash
conda env create -f environment.yml
conda activate ml-pws
```

Requires Python ≥ 3.11. MPI is only needed for the cluster entry points and is an
optional extra: `pip install -e ".[cluster]"`. Development tools (pytest, nbstripout, moto):
`pip install -e ".[dev]"`. Downloading the published data: `pip install -e ".[remote]"`.

Figure 1 uses the **Noto Sans** typeface. Without it matplotlib substitutes silently,
so `figure1.py` warns; use a current release (`conda install -c conda-forge font-ttf-noto`, or
the static fonts from [notofonts](https://github.com/notofonts/latin-greek-cyrillic/releases)).
Debian/Ubuntu's `fonts-noto` ships a 2020 version without the minus sign (U+2212), so negative
exponents on the log axes of Figure 2 render as boxes.

---

## Repository layout

```
ml_pws/                      importable package
├── models/                  stimulus, likelihood, and neural models
│   ├── neuron_models.py       SpikeModel, ConditionalSpikeCNN, StochasticHarmonicOscillator
│   ├── arma_stimulus.py       ARMA / spectral stimulus priors
│   └── ...
├── mutual_information/      the estimators
│   ├── pws.py                 pws_estimate, smc_marginal_estimate
│   ├── particle_filter.py     ParticleFilter, resampling
│   ├── protocols.py           StimulusModel / LikelihoodModel interfaces
│   ├── contrastive_mi.py      MINE, SMILE, InfoNCE baselines
│   └── doe.py                 difference-of-entropies baseline
├── data/                    dataset generation and ground-truth reconstruction
└── run_metadata.py          per-run provenance sidecars

scripts/                     entry points (see the reproduction map)
├── neurons/                 neuron training, PWS, and figures
├── channel_capacity/        stimulus optimisation
└── dev/                     diagnostics, not part of the pipeline

experiments/                 committed results, one directory per study
notebooks/                   exploratory, unmaintained — see notebooks/README.md
reports/figures, reports/tables   published outputs
models.duckdb                neuron training results database
```

`ml_pws/run_metadata.py` writes a `run_metadata.json` beside every trained model
recording the neuron indices, hyperparameters, realised train/validation split, and the
git commit. `ingest_models.py` discovers runs by walking for these sidecars, so a model
that was trained is a model that gets ingested.

## Tests

```bash
pytest              # fast: analytic-ground-truth PWS check + figure rebuild
pytest -m slow      # neural-estimator benchmarks (minutes)
```

`tests/test_pws_gaussian.py` checks `pws_estimate` against the closed-form MI of a
linear-Gaussian channel — the one test that validates a number rather than that code
runs. See `tests/README.md`.

## Citation

Please cite the paper:

```bibtex
@misc{reinhardt2025mlpwsestimatingmutualinformation,
      title={ML-PWS: Estimating the Mutual Information Between Experimental Time Series Using Neural Networks},
      author={Manuel Reinhardt and Gašper Tkačik and Pieter Rein ten Wolde},
      year={2025},
      eprint={2508.16509},
      archivePrefix={arXiv},
      primaryClass={physics.bio-ph},
      url={https://arxiv.org/abs/2508.16509},
}
```

## License

MIT — see [LICENSE](LICENSE). This covers the code; `data/barmovie0113extended.data` is
third-party data under its original terms.

## Author

Manuel Reinhardt ([@manuel-rhdt](https://github.com/manuel-rhdt))
