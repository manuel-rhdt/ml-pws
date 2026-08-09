# Notebooks

**These are exploratory analyses, not part of the reproduction pipeline.** No figure or
table in the paper is produced here — every published output is built by a `make` target
(see the reproduction map in the top-level README).

They are kept for transparency about how the analyses developed, and they are **not
maintained against the current API**. Several will not run as-is: `03_nonlinear.ipynb`,
`09_hmm.ipynb`, and `10_ar_stimulus.ipynb` import `ml_pws.models.smc_estimator`, a JAX
implementation that was removed. Treat them as a record of exploratory work, not as
runnable examples.

Outputs are stripped before committing. Re-strip after running them:

```bash
nbstripout notebooks/*.ipynb        # installed with: pip install -e ".[dev]"
```

Some figures under `reports/figures/` were originally produced by these notebooks rather
than by a `make` rule. Those have been moved to `experiments/archive/superseded/` so that
`reports/figures/` contains only outputs a documented target can rebuild.

| notebook | topic |
|---|---|
| `03_nonlinear.ipynb` | nonlinear model sweeps (α, β) |
| `06_neuron-data.ipynb` | retinal spike data, model fitting and PWS |
| `07_model_comparisons.ipynb` | estimator comparison across gains |
| `08_echo_state_rnn.ipynb` | echo-state-network stimulus |
| `09_hmm.ipynb` | hidden-Markov / AR(2) stimulus |
| `10_ar_stimulus.ipynb` | AR stimulus and state-space models |
| `11_lorenz_attractor.ipynb` | Lorenz-attractor stimulus |
| `12_stochastic_volatility.ipynb` | stochastic-volatility model |
