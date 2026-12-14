.PHONY: data-deps non-git-deps pull-data verify-data push-data neuron-rates data-study-rates data testtest-slow esn-data esn-mi nonlinear-data nonlinear-mi nonlinear-mi-contrastive latent-factor-data latent-factor-mi latent-factor-mi-rank0 latent-factor-mi-rank1 latent-factor-mi-contrastive multi-factor-pilot figures figure2 channel-capacity pbs-channel-capacity channel-capacity-sweep pbs-channel-capacity-sweep pbs-channel-capacity-grid pbs-neurons-train neurons-ingest neurons-pws pbs-neurons-pws neurons-pws-generative pbs-neurons-pws-generative neurons-data-study-config neurons-data-study pbs-neurons-data-study neurons-data-study-figure neurons-table neurons-poisson-figure neurons-pws-convergence neurons-pws-convergence-figure pbs-neurons-pws-convergence pbs-neurons-pws-convergence-singles neurons-pws-convergence-singles-figure neurons-channel-capacity-grid-figure neurons-pws-convergence-generative pbs-neurons-pws-convergence-generative neurons-mixture-sweep-config neurons-mixture-sweep pbs-neurons-mixture-sweep

# Regenerate the synthetic input datasets the Figure 1 sweeps are computed from.
# This was previously declared .PHONY with no rule at all, so the `make data` step the
# README documented as the first reproduction command silently did nothing.
#
# It only builds the HDF5 inputs. Turning them into MI results is the expensive part and
# is a separate, cluster-sized step: `make nonlinear-mi nonlinear-mi-contrastive
# latent-factor-mi`. Rebuilding the figures themselves from the committed results needs
# neither -- just `make figures`.
data: nonlinear-data latent-factor-data

NEURONS := 226 220 219 223 201 215 214 196 225 221 172 218 209 222 208 217 227 123 155 110 135 228 76 171 211 45 165 195 210 111 204 199 193 24 207 83 100 20 169 80 185 102 78 157 213 152 216 87 120 4

ESTIMATE_MI_FLAGS ?= --hidden-size 64 --num-layers 2 --pws-particles 1024

BETA_VALUES := 0.1 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0 14.0 15.0 16.0 17.0 18.0 19.0 20.0
ALPHA_VALUES := 0.1 0.5 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0 5.5 6.0 6.5 7.0 7.5 8.0 8.5 9.0 9.5 10.0

define nonlinear_alpha_rule
data/nonlinear_model/nonlinear_alpha$(1).h5:
	python scripts/generate_nonlinear_dataset.py \
		-o $$@ \
		--n-train 1000 \
		--n-val 1000 \
		--seq-len 30 \
		--tau 0.5 2.5 \
		--sigma 0.44 0.2 \
		--alpha $(1) \
		--dt 0.1 \
		--beta 5.0 \
		--seed 1
endef
$(foreach a,$(ALPHA_VALUES),$(eval $(call nonlinear_alpha_rule,$(a))))

define nonlinear_beta_rule
data/nonlinear_model/nonlinear_beta$(1).h5:
	python scripts/generate_nonlinear_dataset.py \
		-o $$@ \
		--n-train 1000 \
		--n-val 1000 \
		--seq-len 30 \
		--tau 0.5 2.5 \
		--sigma 0.44 0.2 \
		--alpha 10.0 \
		--dt 0.1 \
		--beta $(1) \
		--seed 1
endef
$(foreach b,$(BETA_VALUES),$(eval $(call nonlinear_beta_rule,$(b))))

NONLINEAR_H5_FILES := $(foreach a,$(ALPHA_VALUES),data/nonlinear_model/nonlinear_alpha$(a).h5) $(foreach b,$(BETA_VALUES),data/nonlinear_model/nonlinear_beta$(b).h5)
NONLINEAR_MI_JSON_FILES          := $(patsubst data/nonlinear_model/%.h5,experiments/nonlinear_model/%.json,$(NONLINEAR_H5_FILES))

nonlinear-data: $(NONLINEAR_H5_FILES)

experiments/nonlinear_model/%.json: data/nonlinear_model/%.h5
	mkdir -p $(@D)
	python scripts/estimate_mi.py \
		-i $< \
		-o $@ \
		--num-layers 2 \
		--pws-particles 8192 \
		--hidden-size 32 \
		--n-epochs 400

nonlinear-mi: $(NONLINEAR_MI_JSON_FILES)

INPUT_SCALES := 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2.0

# Define the recipe template
define esn_rule
data/echo_state_network/esn_sr1.0_in$(1)_T20.h5:
	python scripts/generate_esn_dataset.py \
		-o $$@ \
		--reservoir-size 256 \
		--spectral-radius 1.0 \
		--input-scale $(1) \
		--feedback-scale 0.0 \
		--noise-scale 0.1 \
		--esn-seed 41 \
		--seq-len 20
endef
$(foreach in,$(INPUT_SCALES),$(eval $(call esn_rule,$(in),$(ns))))
experiments/echo_state_network/%.json: data/echo_state_network/%.h5
	python scripts/estimate_mi.py \
		-i $< \
		-o $@ \
		--estimators DoE Gaussian PWS ML-PWS \
		$(ESTIMATE_MI_FLAGS)

# Must cover every N that figure1.py's LATENT_FACTOR_N plots. It previously stopped at
# 1000 while the figure also read N=2000 and N=5000, so two of panel (d)'s points were
# committed results with no rule that could regenerate them.
LATENT_FACTOR_N_TRAIN := 20 50 100 200 500 1000 2000 5000

define latent_factor_rule
data/latent_factor/latent_factor_N$(1).h5:
	python scripts/generate_latent_factor_dataset.py \
		-o $$@ \
		--n-train $(1) \
		--n-val 1000 \
		--seq-len 100 \
		--seed 0
endef
$(foreach n,$(LATENT_FACTOR_N_TRAIN),$(eval $(call latent_factor_rule,$(n))))

LATENT_FACTOR_H5_FILES := $(foreach n,$(LATENT_FACTOR_N_TRAIN),data/latent_factor/latent_factor_N$(n).h5)

latent-factor-data: $(LATENT_FACTOR_H5_FILES)

# --- DoE / PWS / ML-PWS (rank 1) ---
LATENT_FACTOR_MI_FLAGS_RANK1 ?= --estimators DoE PWS ML-PWS \
	--hidden-size 64 --num-layers 2 --n-epochs 400 --pws-particles 1024 --rank 1

experiments/latent_factor_rank1/%.json: data/latent_factor/%.h5
	mkdir -p $(@D)
	python scripts/estimate_mi.py \
		-i $< \
		-o $@ \
		$(LATENT_FACTOR_MI_FLAGS_RANK1)

LATENT_FACTOR_JSON_FILES_RANK1 := $(patsubst data/latent_factor/%.h5,experiments/latent_factor_rank1/%.json,$(LATENT_FACTOR_H5_FILES))

latent-factor-mi-rank1: $(LATENT_FACTOR_JSON_FILES_RANK1)

# --- DoE / PWS / ML-PWS (rank 0, diagonal) ---
LATENT_FACTOR_MI_FLAGS_RANK0 ?= --estimators DoE PWS ML-PWS \
	--hidden-size 64 --num-layers 2 --n-epochs 400 --pws-particles 1024 --rank 0

experiments/latent_factor_rank0/%.json: data/latent_factor/%.h5
	mkdir -p $(@D)
	python scripts/estimate_mi.py \
		-i $< \
		-o $@ \
		$(LATENT_FACTOR_MI_FLAGS_RANK0)

LATENT_FACTOR_JSON_FILES_RANK0 := $(patsubst data/latent_factor/%.h5,experiments/latent_factor_rank0/%.json,$(LATENT_FACTOR_H5_FILES))

latent-factor-mi-rank0: $(LATENT_FACTOR_JSON_FILES_RANK0)

latent-factor-mi: latent-factor-mi-rank0 latent-factor-mi-rank1 latent-factor-mi-contrastive

# --- Multi-factor model (high-dimensional output), pilot: d=20, k=3, N=1000 ---
MULTI_FACTOR_PILOT_H5 := data/multi_factor/multi_factor_d20_k3_N1000.h5
MULTI_FACTOR_PILOT_RANKS := 0 1 3
MULTI_FACTOR_MI_FLAGS ?= --estimators DoE PWS ML-PWS \
	--hidden-size 64 --num-layers 2 --n-epochs 400 --pws-particles 1024

data/multi_factor/multi_factor_d20_k3_N%.h5:
	python scripts/generate_multi_factor_dataset.py \
		-o $@ --n-train $* --n-val 1000 --seq-len 100 \
		--d 20 --alphas 1.0 -1.0 0.5 --seed 0

experiments/multi_factor_pilot/rank%.json: $(MULTI_FACTOR_PILOT_H5)
	mkdir -p $(@D)
	python scripts/estimate_mi.py -i $< -o $@ $(MULTI_FACTOR_MI_FLAGS) --rank $*

# Training-size sweep at the true rank (N=1000 is the pilot's rank3.json)
experiments/multi_factor_pilot/rank3_N%.json: data/multi_factor/multi_factor_d20_k3_N%.h5
	mkdir -p $(@D)
	python scripts/estimate_mi.py -i $< -o $@ $(MULTI_FACTOR_MI_FLAGS) --rank 3

# Output-dimension sweep at the true rank (d=20 is rank3_N5000.json)
define multi_factor_d_rule
data/multi_factor/multi_factor_d$(1)_k3_N5000.h5:
	python scripts/generate_multi_factor_dataset.py \
		-o $$@ --n-train 5000 --n-val 1000 --seq-len 100 \
		--d $(1) --alphas 1.0 -1.0 0.5 --seed 0

experiments/multi_factor_pilot/rank3_N5000_d$(1).json: data/multi_factor/multi_factor_d$(1)_k3_N5000.h5
	mkdir -p $$(@D)
	python scripts/estimate_mi.py -i $$< -o $$@ $$(MULTI_FACTOR_MI_FLAGS) --rank 3
endef
$(foreach d,3 10 50,$(eval $(call multi_factor_d_rule,$(d))))

# Particle-number convergence of PWS and ML-PWS for any pilot result
experiments/multi_factor_pilot/convergence/%.json: experiments/multi_factor_pilot/%.json
	mkdir -p $(@D)
	python scripts/pws_particle_convergence.py --result $< --output $@

# Headline values: all validation trials at M=4096, from the saved models
experiments/multi_factor_pilot/M4096/%.json: experiments/multi_factor_pilot/%.json
	mkdir -p $(@D)
	python scripts/pws_particle_convergence.py --result $< --output $@ \
		--particles 4096 --n-trials 1000 --repeats 1

# --- Mixed multi-factor model: 5-D stimulus, k=5, N=5000 ---
MIXED_FACTOR_MI_FLAGS ?= $(MULTI_FACTOR_MI_FLAGS) --separate-checkpoints
define mixed_factor_data
data/mixed_factor/mixed_d$(1)_N5000.h5:
	python scripts/generate_mixed_factor_dataset.py -o $$@ --d $(1)
endef
define mixed_factor_result
experiments/mixed_factor/d$(1)_rank$(2).json: data/mixed_factor/mixed_d$(1)_N5000.h5
	mkdir -p $$(@D)
	python scripts/estimate_mi.py -i $$< -o $$@ $$(MIXED_FACTOR_MI_FLAGS) --rank $(2)
endef
$(foreach d,20 50,$(eval $(call mixed_factor_data,$(d))))
$(foreach d,20 50,$(foreach r,0 1 2 4 5 8,$(eval $(call mixed_factor_result,$(d),$(r)))))

# The same runs with gradient clipping, kept apart from the unclipped ones
define mixed_factor_clip_result
experiments/mixed_factor/clip5/d$(1)_rank$(2).json: data/mixed_factor/mixed_d$(1)_N5000.h5
	mkdir -p $$(@D)
	python scripts/estimate_mi.py -i $$< -o $$@ $$(MIXED_FACTOR_MI_FLAGS) --grad-clip 5 --rank $(2)
endef
$(foreach d,20 50,$(foreach r,0 1 2 4 5 8,$(eval $(call mixed_factor_clip_result,$(d),$(r)))))

# Separable control (equal stimulus variances) for checking the particle filter
data/mixed_factor/separable_d20.h5:
	python scripts/generate_mixed_factor_dataset.py -o $@ --d 20 \
		--n-train 8 --stim-variances 1 1 1 1 1

experiments/mixed_factor/filter_check/%.json: data/mixed_factor/%.h5
	mkdir -p $(@D)
	python scripts/exact_filter_convergence.py --data $< --output $@

experiments/mixed_factor/convergence/%.json: experiments/mixed_factor/%.json
	mkdir -p $(@D)
	python scripts/pws_particle_convergence.py --result $< --output $@

# Headline values: all validation trials at M=8192, from the saved models
experiments/mixed_factor/M8192/%.json: experiments/mixed_factor/%.json
	mkdir -p $(@D)
	python scripts/pws_particle_convergence.py --result $< --output $@ \
		--particles 8192 --n-trials 1000 --repeats 1

multi-factor-pilot: $(foreach r,$(MULTI_FACTOR_PILOT_RANKS),experiments/multi_factor_pilot/rank$(r).json)

# --- Latent factor, training-data budget (Figure 1d and the SI critic figures) ---
# train = val = test = N, with an independent dataset for each of the 10 training seeds
# (generator seed 100 + 10*k).
LATENT_BUDGET_N := 20 50 100 200 500 1000 2000 5000 10000
BUDGET_SEEDS := 0 1 2 3 4 5 6 7 8 9

define latent_budget_rule
data/latent_factor_budget/seed$(1)/latent_factor_N$(2).h5:
	python scripts/generate_latent_factor_dataset.py -o $$@ \
		--n-train $(2) --n-val $(2) --n-test $(2) --seq-len 100 --seed $$$$((100 + 10 * $(1)))
endef
$(foreach k,$(BUDGET_SEEDS),$(foreach n,$(LATENT_BUDGET_N),$(eval $(call latent_budget_rule,$(k),$(n)))))

LATENT_BUDGET_H5_FILES := $(foreach k,$(BUDGET_SEEDS),$(foreach n,$(LATENT_BUDGET_N),data/latent_factor_budget/seed$(k)/latent_factor_N$(n).h5))

latent-budget-data: $(LATENT_BUDGET_H5_FILES)

# DoE and ML-PWS (rank 1 and mean-field).  The stem is seed<k>/latent_factor_N<n>.
budget_seed = $(patsubst seed%/,%,$(dir $*))

experiments/budget/latent_factor_rank1/%.json: data/latent_factor_budget/%.h5
	mkdir -p $(@D)
	python scripts/estimate_mi.py -i $< -o $@ --seed $(budget_seed) --estimators DoE ML-PWS \
		--hidden-size 64 --num-layers 2 --n-epochs 400 --pws-particles 1024 --rank 1

experiments/budget/latent_factor_rank0/%.json: data/latent_factor_budget/%.h5
	mkdir -p $(@D)
	python scripts/estimate_mi.py -i $< -o $@ --seed $(budget_seed) --estimators DoE ML-PWS \
		--hidden-size 64 --num-layers 2 --n-epochs 400 --pws-particles 1024 --rank 0

# --- Contrastive estimators of Figure 1 (MINE / SMILE / InfoNCE, feed-forward critic) ---
# Mini-batches of 256; validation and test estimates use all trials in one score matrix.
# One run per dataset, estimator and seed; all training settings are in
# scripts/recurrent_critic.py.
CONTRASTIVE_ESTIMATORS := InfoNCE MINE SMILE
FEEDFORWARD_LATENT_N := 100 200 500 1000 2000 5000 10000
FEEDFORWARD_DIR := experiments/feedforward_critic_b256

# $(1) model, $(2) dataset, $(3) estimator, $(4) seed, $(5) input file
define feedforward_rule
$(FEEDFORWARD_DIR)/$(1)/$(3)/seed$(4)/$(2).json: $(5)
	PYTHONPATH=.:scripts python scripts/recurrent_critic.py run --critic feedforward $(1) $(2) $(3) $(4)
endef
$(foreach e,$(CONTRASTIVE_ESTIMATORS),$(foreach k,$(BUDGET_SEEDS),\
  $(foreach f,$(NONLINEAR_H5_FILES),$(eval $(call feedforward_rule,nonlinear,$(basename $(notdir $(f))),$(e),$(k),$(f))))\
  $(foreach n,$(FEEDFORWARD_LATENT_N),$(eval $(call feedforward_rule,latent,latent_factor_N$(n),$(e),$(k),data/latent_factor_budget/seed$(k)/latent_factor_N$(n).h5)))))

FEEDFORWARD_NONLINEAR_JSON_FILES := $(foreach e,$(CONTRASTIVE_ESTIMATORS),$(foreach k,$(BUDGET_SEEDS),\
  $(patsubst data/nonlinear_model/%.h5,$(FEEDFORWARD_DIR)/nonlinear/$(e)/seed$(k)/%.json,$(NONLINEAR_H5_FILES))))
FEEDFORWARD_LATENT_JSON_FILES := $(foreach e,$(CONTRASTIVE_ESTIMATORS),$(foreach k,$(BUDGET_SEEDS),\
  $(foreach n,$(FEEDFORWARD_LATENT_N),$(FEEDFORWARD_DIR)/latent/$(e)/seed$(k)/latent_factor_N$(n).json)))

nonlinear-mi-contrastive: $(FEEDFORWARD_NONLINEAR_JSON_FILES)
latent-factor-mi-contrastive: $(FEEDFORWARD_LATENT_JSON_FILES)

# --- Recurrent critic (SI) ---
# Training: scripts/recurrent_critic.py (one run), scripts/modal_recurrent_critic.py (GPU).
# Result JSONs are in git; the checkpoints are in the data bucket
# (make pull-data PULL=experiments/recurrent_critic/checkpoints).
RECURRENT_CKPTS = experiments/recurrent_critic/checkpoints/*/*/*/*.ckpt
# the feed-forward critic trained the same way, for the SI comparison
FEEDFORWARD_CKPTS = experiments/feedforward_critic_b256/checkpoints/*/*/*/*.ckpt

smile-clip-scores:
	PYTHONPATH=.:scripts python scripts/evaluate_smile_clip.py

si-recurrent-figures:
	python scripts/figure_si_recurrent_critic.py
	python scripts/figure_si_smile_clip.py

# --- Data files the targets use ---
# `make data-deps` lists every data file used, tracked or not, with its git status and
# whether it is on disk; `make non-git-deps` shows only those git does not track: the
# generated HDF5 datasets (rebuild one with `make <path>`) and the model checkpoints,
# which are gitignored and need retraining or an archive.  The checkpoint list is the
# neuron globs below plus whatever the result JSONs under experiments/ record.  Add new
# datasets here.
DATA_DEPS_STATIC = data/barmovie0113extended.data models.duckdb
NON_GIT_H5_FILES = $(NONLINEAR_H5_FILES) \
	$(LATENT_BUDGET_H5_FILES) \
	$(foreach in,$(INPUT_SCALES),data/echo_state_network/esn_sr1.0_in$(in)_T20.h5) \
	$(LATENT_FACTOR_H5_FILES) \
	$(foreach n,1000 2000 5000,data/multi_factor/multi_factor_d20_k3_N$(n).h5) \
	$(foreach d,3 10 50,data/multi_factor/multi_factor_d$(d)_k3_N5000.h5) \
	$(foreach d,20 50,data/mixed_factor/mixed_d$(d)_N5000.h5) \
	data/mixed_factor/separable_d20.h5

# The per-epoch rate CSVs that models.duckdb is ingested from, packed into one archive
# (802 files, 1.3 GB -> 52 MB). Sorted and with fixed metadata, so it is reproducible.
NEURON_RATES = data/neuron_rates.tar.xz

# data_study_figure.py reads one thing from each data-study run's rates/: the experiment PSTH,
# which is the fixed validation data and identical at every epoch. So the latest epoch's CSV
# of each of the 100 runs is enough (all 1100 CSVs are 2.8 GB; these are 258 MB, ~30 MB packed).
DATA_STUDY_RATES = data/data_study_rates.tar.xz

DATA_DEPS_CMD = python scripts/dev/data_deps.py \
	--static $(DATA_DEPS_STATIC) \
	--generated $(NON_GIT_H5_FILES) $(NEURON_RATES) $(DATA_STUDY_RATES) \
	--checkpoints "$(JOINT_CKPT)" "$(SINGLE_CKPT)" "$(RECURRENT_CKPTS)" "$(FEEDFORWARD_CKPTS)"

data-deps:
	@$(DATA_DEPS_CMD)

non-git-deps:
	@$(DATA_DEPS_CMD) --untracked-only

# --- Shared copy of the non-git files (S3-compatible bucket, e.g. public Backblaze B2) ---
# data-manifest.json records the remote and each file's sha256; ml_pws/data/remote.py does
# the transfer (fsspec + s3fs: pip install -e ".[remote]").
#   make pull-data                       fetch whatever is missing or corrupt
#   make pull-data PULL='data/mixed_factor experiments/mixed_factor'   only these
#   make verify-data                     offline check of local files against the manifest
#   make push-data                       publish what is present here (needs AWS_ACCESS_KEY_ID
#                                        and AWS_SECRET_ACCESS_KEY; commit the manifest after)
PULL ?=
pull-data:
	python -m ml_pws.data.remote pull $(PULL)

verify-data:
	python -m ml_pws.data.remote verify $(PULL)

# Builds the rate-CSV archive first when the CSVs are on this machine (the cluster).
push-data: $(if $(wildcard experiments/neurons/*/version_*/rates),$(NEURON_RATES)) \
           $(if $(wildcard experiments/neurons_data_study/*/version_*/rates),$(DATA_STUDY_RATES))
	$(DATA_DEPS_CMD) --untracked-only --paths | python -m ml_pws.data.remote push -

$(NEURON_RATES):
	find experiments/neurons -path '*/rates/epoch=*.csv' -print0 | LC_ALL=C sort -z | \
	  XZ_OPT='-6 -T0' tar --null -T - --mtime=@0 --owner=0 --group=0 --numeric-owner --mode='u=rw,go=r' -cJf $@

# Fetch the published rate CSVs and unpack them into experiments/neurons/*/version_*/rates/,
# after which `rm models.duckdb && make models.duckdb` rebuilds the results database.
neuron-rates:
	python -m ml_pws.data.remote pull $(NEURON_RATES)
	tar -xJf $(NEURON_RATES)

$(DATA_STUDY_RATES):
	for d in experiments/neurons_data_study/*/version_*/rates; do \
	  n=$$(ls $$d | sed -n 's/^epoch=\([0-9]*\)\.csv$$/\1/p' | sort -n | tail -1); \
	  echo "$$d/epoch=$$n.csv"; \
	done | LC_ALL=C sort | XZ_OPT='-6 -T0' tar -T - --mtime=@0 --owner=0 --group=0 --numeric-owner --mode='u=rw,go=r' -cJf $@

# Fetch the data-study rate CSVs; `make neurons-data-study-figure` then builds from a clone.
data-study-rates:
	python -m ml_pws.data.remote pull $(DATA_STUDY_RATES)
	tar -xJf $(DATA_STUDY_RATES)

# All targets distributed across PBS array jobs — one entry per slot.
# Array size: make -s print-PBS_N_JOBS  (prints the -J upper bound)
PBS_TARGETS := \
    $(NONLINEAR_MI_JSON_FILES) \
    $(FEEDFORWARD_NONLINEAR_JSON_FILES) \
    $(LATENT_FACTOR_JSON_FILES_RANK0) \
    $(LATENT_FACTOR_JSON_FILES_RANK1) \
    $(FEEDFORWARD_LATENT_JSON_FILES)

PBS_N_JOBS := $(shell echo $$(($(words $(PBS_TARGETS)) - 1)))

# Generic variable printer: make print-VARNAME
print-%:
	@echo $($*)

# ── Channel capacity ──────────────────────────────────────────────────────────
# Runs channel capacity optimisation on the joint model only (neurons_range(50)).
# Outputs are written per version under the joint model's version dir.
# Skip logic is handled by the script (checks for channel_capacity.json).
#
# The optimisation runs at an intermediate particle count (CC_M) where the SMC bias is
# small enough not to distort the argmax; the *reported* capacity is then obtained from
# channel-capacity-sweep, an M sweep + 1/M->0 extrapolation at the optimum (see below).
#
# Overridable variables:
#   CC_METHOD           gp or grad                               (default: gp)
#   CC_N                sample count for MI estimation           (default: 1000)
#   CC_M                SMC particles for the optimisation loop  (default: 4000)
#   CC_BATCH_SIZE       trials run in parallel during SMC        (default: 16)
#                       peak memory ~ CC_BATCH_SIZE x CC_M; lower it when raising CC_M
#   CC_T                sequence length in steps (100 = 1 s)     (default: 100)
#   CC_F0_MAX           upper bound on centre frequency in Hz    (default: 50)
#   CC_N_BANDS          number of spectral bands / resonators    (default: 1)
#   CC_SEED             random seed                              (default: 1234)
#   CC_GRAD_N_STEPS     optimisation steps (grad only)           (default: 500)
#   CC_GRAD_LR          Adam learning rate (grad only)           (default: 3e-3)
#   CC_GP_N_CALLS       total GP evaluations (gp only)           (default: 50)
#   CC_GP_N_RAND_STARTS random initialisation points (gp only)   (default: 8)
#   CC_VERSION          joint model version whose optimal stimulus is used for generative PWS (default: 22)
#                       Version 22 is the joint model reported in the paper (Figure 2 and
#                       reports/tables/neuron_table.tex). It is defined in
#                       dropout40_sweep_config.json -- hidden_size 256, dropout 0.2 -- not in
#                       config.json, whose joint entry is version 0.
#   CC_SWEEP_M_VALUES   particle counts for the final capacity M sweep

CC_N                ?= 1000
CC_M                ?= 4096
CC_BATCH_SIZE       ?= 16
CC_T                ?= 100
CC_F0_MAX           ?= 50
CC_N_BANDS          ?= 1
CC_SEED             ?= 1234
CC_GRAD_N_STEPS     ?= 500
CC_GRAD_LR          ?= 3e-3
CC_GP_N_CALLS       ?= 50
CC_GP_N_RAND_STARTS ?= 8
CC_VERSION          ?= 22

# Checkpoint selection replaces the old "config file + --model-filter" pair, since
# estimate_pws.py now reads each run's neurons and dataset from the run_metadata.json
# beside its checkpoint. Left unquoted deliberately: if the files exist the shell
# expands them, and if they do not the literal pattern reaches estimate_pws.py, which
# expands it itself. Either way a job submitted before training finishes still works.
JOINT_CKPT   = $(abspath experiments/neurons/joint_neurons)/version_$(CC_VERSION)/checkpoints/*.ckpt
SINGLE_CKPT  = $(abspath experiments/neurons)/neuron_*/version_0/checkpoints/*.ckpt
ALL_CKPT     = $(JOINT_CKPT) $(SINGLE_CKPT)

CC_METHOD ?= gp
CC_ARGS = $(abspath experiments/neurons/config.json) \
	--method $(CC_METHOD) \
	--N $(CC_N) --M $(CC_M) --batch-size $(CC_BATCH_SIZE) --T $(CC_T) \
	--n-bands $(CC_N_BANDS) --seed $(CC_SEED) \
	--model-filter joint_neurons \
	$(if $(filter grad,$(CC_METHOD)),\
		--n-steps $(CC_GRAD_N_STEPS) --lr $(CC_GRAD_LR),\
		--n-calls $(CC_GP_N_CALLS) --n-random-starts $(CC_GP_N_RAND_STARTS))

# Path to the joint model's channel_capacity.json (used as optimal stimulus for all neurons)
CC_JSON = experiments/neurons/joint_neurons/version_$(CC_VERSION)/channel_capacity.json
# Output of channel-capacity-sweep below (the capacity optimum, not the experimental
# stimulus) -- see neurons-pws-convergence-capacity-figure further down.
CC_GENERATIVE_JSON = experiments/neurons/joint_neurons/version_$(CC_VERSION)/pws_generative_convergence.json

channel-capacity: experiments/neurons/config.json
	python scripts/channel_capacity/channel_capacity.py $(CC_ARGS)

pbs-channel-capacity: experiments/neurons/config.json
	qsub \
	  -N channel_capacity \
	  -v SCRIPT_PATH=$(abspath scripts/channel_capacity/channel_capacity.py),SCRIPT_ARGS="$(CC_ARGS)" \
	  scripts/neurons/pbs_submit.sh

# Final (bias-corrected) capacity: evaluate MI at the CC optimum across a range of M on
# one shared synthetic dataset and extrapolate 1/M -> 0.  Reads channel_capacity.json;
# writes pws_generative_convergence.json (incl. capacity_extrapolated) into the joint
# model's version dir.  Run after channel-capacity; pws_convergence_figure.py plots it.
CC_SWEEP_M_VALUES ?= 2000 4000 6000 8000 10000 12000
CC_SWEEP_ARGS = --checkpoint $(JOINT_CKPT) \
	--mode generative-convergence \
	--channel-capacity-json $(abspath $(CC_JSON)) \
	--T $(CC_T) \
	--m-values $(CC_SWEEP_M_VALUES)

channel-capacity-sweep: experiments/neurons/config.json $(CC_JSON)
	python scripts/neurons/estimate_pws.py $(CC_SWEEP_ARGS)

experiments/neurons/pbs_cc_capacity_sweep.jobid: experiments/neurons/config.json
	qsub \
	  -N cc_capacity_sweep \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/estimate_pws.py),SCRIPT_ARGS="$(CC_SWEEP_ARGS)" \
	  scripts/neurons/pbs_submit.sh > $@

pbs-channel-capacity-sweep: experiments/neurons/pbs_cc_capacity_sweep.jobid

# Grid-search alternative to the GP search above: evaluates MI at a fixed (zeta, f0)
# grid instead of an adaptive sequential search, parallelized as one independent PBS
# job per grid point (vs. the GP search's one long sequential job). Each point's
# target is a .jobid file (qsub's own stdout, same idiom as pbs_cc_capacity_sweep.jobid
# above) so `make` tracks "already submitted" via ordinary file freshness; reruns only
# submit grid points not yet submitted. The MI result itself is written later,
# asynchronously, by the PBS job (--mode generative with explicit --zeta/--f0-hz,
# see estimate_pws.py) to the matching .json path next to each .jobid file.
#
# Run: make pbs-channel-capacity-grid -j 20
#
# Grid points are fixed literals, not Makefile variables: 8 points each, zeta
# log-spaced over [0.1, 10.0], f0 linearly spaced over [0.5, 20.0] Hz. To use a
# different grid, edit CC_GRID_ZETA_VALUES/CC_GRID_F0_VALUES directly -- regenerate
# with numpy and paste the result in, e.g.:
#   python3 -c "import numpy as np; print(' '.join(f'{v:.4f}' for v in np.geomspace(0.1, 10.0, 8)))"
#   python3 -c "import numpy as np; print(' '.join(f'{v:.4f}' for v in np.linspace(0.5, 20.0, 8)))"
CC_GRID_ZETA_VALUES := 0.1000 0.1931 0.3728 0.7197 1.3895 2.6827 5.1795 10.0000
CC_GRID_F0_VALUES   := 0.5000 3.2857 6.0714 8.8571 11.6429 14.4286 17.2143 20.0000

CC_GRID_DIR = experiments/neurons/joint_neurons/version_$(CC_VERSION)/channel_capacity_grid

# Particle-count sweep at the stimulus used for the capacity marker in Fig. 2(c).
# Match the grid run's N, T, and warmup and include its M=4096 for comparison.
# Use the saved MI time series to extrapolate the 0.5 s-to-end rate in the figure.
CC_OPTIMUM_SWEEP_STIMULUS ?= $(CC_GRID_DIR)/zeta_0.3728_f0_14.4286.json
CC_OPTIMUM_SWEEP_M_VALUES ?= 2048 4096 8192 12288 16384 20480
CC_OPTIMUM_SWEEP_JSON = experiments/neurons/joint_neurons/version_$(CC_VERSION)/pws_generative_convergence_grid_optimum.json
# 4 s sweep (N=830, warmup 50, M=6000..20000, run on Modal GPUs) behind the Fig. 2(c) capacity marker.
CC_CAPACITY_JSON = experiments/neurons/joint_neurons/version_$(CC_VERSION)/pws_generative_convergence_T400_warmup50.json

CC_OPTIMUM_SWEEP_ARGS = --checkpoint $(JOINT_CKPT) \
	--mode generative-convergence \
	--channel-capacity-json $(abspath $(CC_OPTIMUM_SWEEP_STIMULUS)) \
	--N 1000 --T 100 --warmup 50 \
	--m-values $(CC_OPTIMUM_SWEEP_M_VALUES) \
	--output $(abspath $(CC_OPTIMUM_SWEEP_JSON))

.PHONY: channel-capacity-optimum-sweep pbs-channel-capacity-optimum-sweep
channel-capacity-optimum-sweep: $(CC_OPTIMUM_SWEEP_STIMULUS)
	python scripts/neurons/estimate_pws.py $(CC_OPTIMUM_SWEEP_ARGS)

pbs-channel-capacity-optimum-sweep: $(CC_OPTIMUM_SWEEP_STIMULUS)
	qsub \
	  -N cc_optimum_sweep \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/estimate_pws.py),SCRIPT_ARGS="$(CC_OPTIMUM_SWEEP_ARGS)" \
	  scripts/neurons/pbs_submit.sh

CC_GRID_JOBIDS := $(foreach z,$(CC_GRID_ZETA_VALUES),$(foreach f,$(CC_GRID_F0_VALUES),$(CC_GRID_DIR)/zeta_$(z)_f0_$(f).jobid))

$(CC_GRID_DIR)/zeta_%.jobid: experiments/neurons/config.json
	@mkdir -p $(@D)
	$(eval PARTS := $(subst _f0_, ,$*))
	qsub \
	  -N cc_grid \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/estimate_pws.py),SCRIPT_ARGS="--checkpoint $(JOINT_CKPT) --mode generative --zeta $(word 1,$(PARTS)) --f0-hz $(word 2,$(PARTS)) --N $(CC_N) --M $(CC_M) --T $(CC_T) --output $(abspath $(@:.jobid=.json))" \
	  scripts/neurons/pbs_submit.sh > $@

pbs-channel-capacity-grid: $(CC_GRID_JOBIDS)

# Figure: reads whatever grid JSON files are already written (async PBS outputs);
# rerun once more grid points complete. The version is in the filename so figures
# for different joint runs coexist instead of overwriting each other; the stem
# selects the version dir, so `make reports/figures/neurons/channel_capacity_grid_heatmap_v15.pdf`
# works directly, and `make neurons-channel-capacity-grid-figure CC_VERSION=15` is the same build.
CC_GRID_FIG = reports/figures/neurons/channel_capacity_grid_heatmap_v$(CC_VERSION).pdf

reports/figures/neurons/channel_capacity_grid_heatmap_v%.pdf: scripts/neurons/channel_capacity_grid_figure.py
	python scripts/neurons/channel_capacity_grid_figure.py \
	  --grid-dir experiments/neurons/joint_neurons/version_$*/channel_capacity_grid \
	  --out $@

neurons-channel-capacity-grid-figure: $(CC_GRID_FIG)

# ── Neuron experiments ─────────────────────────────────────────────────────────
# Three-step workflow:
#   1. experiments/neurons/config.json  – generate config (make_config.py)
#   2. pbs-neurons-train                – submit PBS training job (MPI, one rank per model run)
#   3. neurons-ingest                   – ingest CSV results into models.duckdb

experiments/neurons/config.json: scripts/neurons/make_config.py
	python scripts/neurons/make_config.py experiments/neurons/config.json --single-epochs 50 --joint-epochs 50 --neurons $(NEURONS)

experiments/neurons/pbs_train.jobid: experiments/neurons/config.json
	qsub \
	  -N neurons_train \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/train_models.py),SCRIPT_ARGS=$(abspath experiments/neurons/config.json) \
	  scripts/neurons/pbs_submit.sh > $@

experiments/neurons/pbs_pws.jobid: experiments/neurons/config.json experiments/neurons/pbs_train.jobid
	qsub \
	  -N neurons_pws \
	  -W depend=afterok:$$(cat experiments/neurons/pbs_train.jobid) \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/estimate_pws.py),SCRIPT_ARGS="--checkpoint $(ALL_CKPT)" \
	  scripts/neurons/pbs_submit.sh > $@

pbs-neurons-train: experiments/neurons/pbs_train.jobid
pbs-neurons-pws:   experiments/neurons/pbs_pws.jobid

# ingest_models.py discovers runs by walking experiments/neurons for
# <name>/version_<n>/run_metadata.json, so every model that was actually trained is
# picked up. It used to be driven by config.json, which silently omitted the joint
# model this figure reports (joint_neurons version 22 lives in
# dropout40_sweep_config.json), producing a database that was missing it with no error.
# Rebuilt from scratch each time: DuckDB does not shrink a file on DELETE, and the
# rates trim inside the script relies on starting clean.
models.duckdb: $(wildcard experiments/neurons/*/version_*/metrics.csv)
	rm -f $@ $@.wal
	python scripts/neurons/ingest_models.py --scan-dir experiments/neurons --db $@

neurons-pws: experiments/neurons/config.json
	python scripts/neurons/estimate_pws.py --checkpoint $(ALL_CKPT)

# ── Training-data-amount study ─────────────────────────────────────────────────
# Trains the best single-neuron model and the joint model at several training-set
# fractions, then plots correlation and log-likelihood (val_loss) vs. amount of
# training data. Reuses train_models.py unchanged. Requires models.duckdb so the
# best single neuron can be selected (same rule as figure2.py).
#
# Overridable variables:
#   DATA_STUDY_FRACTIONS  training-set fractions to sweep   (default: 0.1 .. 1.0)
#   DATA_STUDY_EPOCHS     max epochs per run                (default: 50)
#   DATA_STUDY_SEED       seed for the random subset        (default: 0)
#   DATA_STUDY_NEURON     single-neuron index override      (default: best in db)

DATA_STUDY_FRACTIONS   ?= 0.1 0.25 0.5 0.75 1.0
DATA_STUDY_EPOCHS      ?= 50
DATA_STUDY_SEED        ?= 0
DATA_STUDY_REPEATS     ?= 10
DATA_STUDY_NEURON      ?=
DATA_STUDY_HIDDEN_SIZE ?=
DATA_STUDY_DROPOUT     ?=

DATA_STUDY_CONFIG = experiments/neurons_data_study/config.json

$(DATA_STUDY_CONFIG): scripts/neurons/make_data_study_config.py models.duckdb
	python scripts/neurons/make_data_study_config.py $@ \
		--db models.duckdb \
		--fractions $(DATA_STUDY_FRACTIONS) \
		--single-epochs $(DATA_STUDY_EPOCHS) --joint-epochs $(DATA_STUDY_EPOCHS) \
		--seed $(DATA_STUDY_SEED) \
		--repeats $(DATA_STUDY_REPEATS) \
		$(if $(DATA_STUDY_NEURON),--neuron $(DATA_STUDY_NEURON)) \
		$(if $(DATA_STUDY_HIDDEN_SIZE),--hidden-size $(DATA_STUDY_HIDDEN_SIZE)) \
		$(if $(DATA_STUDY_DROPOUT),--dropout $(DATA_STUDY_DROPOUT))

neurons-data-study-config: $(DATA_STUDY_CONFIG)

neurons-data-study: $(DATA_STUDY_CONFIG)
	python scripts/neurons/train_models.py $(abspath $(DATA_STUDY_CONFIG))

pbs-neurons-data-study: $(DATA_STUDY_CONFIG)
	qsub \
	  -N neurons_data_study \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/train_models.py),SCRIPT_ARGS=$(abspath $(DATA_STUDY_CONFIG)) \
	  scripts/neurons/pbs_submit.sh

reports/figures/data_study.pdf: $(DATA_STUDY_CONFIG) scripts/neurons/data_study_figure.py
	python scripts/neurons/data_study_figure.py --config $(DATA_STUDY_CONFIG) --out $@

neurons-data-study-figure: reports/figures/data_study.pdf

# ── Shared-gain mixture sweep ──────────────────────────────────────────────────
# Retrains the current best joint model with the shared-gain mixture emission at
# several (n_states, rank) settings. The point is to test whether marginalising a
# low-rank population state closes the noise-correlation deficit that inflates the
# generative MI: the Poisson emission is conditionally independent across neurons,
# so it cannot produce zero-lag noise correlations at all (measured: real 0.076 vs
# model 0.041, and zero excess lag-0 synchrony), and independent noise averages out
# over 50 neurons, making the model population decode the stimulus far too well.
#
# The 1:1 variant reproduces the plain Poisson model exactly and is the matched
# control -- same epoch budget and code path as the mixture runs, unlike version_22.
#
# Overridable:
#   MIXTURE_VARIANTS   n_states:rank pairs           (default: 1:1 4:1 8:1 16:1 8:2 16:2)
#   MIXTURE_BASE       run_metadata to inherit from  (default: version_22, current best)
#   MIXTURE_VERSION0   version of the first run      (default: 100)
#   MIXTURE_EPOCHS     max epochs                    (default: the base run's)

MIXTURE_VARIANTS ?= 1:1 4:1 8:1 16:1 8:2 16:2
MIXTURE_BASE     ?= experiments/neurons/joint_neurons/version_22/run_metadata.json
MIXTURE_VERSION0 ?= 100
MIXTURE_EPOCHS   ?=

MIXTURE_CONFIG = experiments/neurons/mixture_sweep_config.json

$(MIXTURE_CONFIG): scripts/neurons/make_mixture_sweep_config.py $(MIXTURE_BASE)
	python scripts/neurons/make_mixture_sweep_config.py $@ \
	  --base-metadata $(MIXTURE_BASE) \
	  --variants $(MIXTURE_VARIANTS) \
	  --start-version $(MIXTURE_VERSION0) \
	  $(if $(MIXTURE_EPOCHS),--epochs $(MIXTURE_EPOCHS))

neurons-mixture-sweep-config: $(MIXTURE_CONFIG)

neurons-mixture-sweep: $(MIXTURE_CONFIG)
	python scripts/neurons/train_models.py $(abspath $(MIXTURE_CONFIG))

# One MPI rank per variant so the runs train in parallel rather than sequentially:
# train_models.py strides models across ranks (models[rank::size]). The -l overrides
# pbs_submit.sh's own single-chunk directive.
experiments/neurons/pbs_mixture_sweep.jobid: $(MIXTURE_CONFIG)
	qsub \
	  -N neurons_mixture_sweep \
	  -l select=6:ncpus=8:mpiprocs=1 \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/train_models.py),SCRIPT_ARGS=$(abspath $(MIXTURE_CONFIG)) \
	  scripts/neurons/pbs_submit.sh > $@

pbs-neurons-mixture-sweep: experiments/neurons/pbs_mixture_sweep.jobid

# ── Generative PWS (optimal stimulus from joint model channel capacity) ────────
# Uses the optimal stimulus from the joint model's channel_capacity.json to estimate
# MI for all neurons. Requires channel capacity to have been run first.
# Full PBS chain: pbs-neurons-train → pbs-neurons-pws-generative
#   (training → channel capacity on joint model → generative PWS for all neurons)
#
# Overridable:
#   PWS_GEN_T    sequence length for generative samples  (default: 50)
#   CC_VERSION   joint model version to use              (default: 0, see CC_JSON above)

PWS_GEN_T ?= 50

neurons-pws-generative: experiments/neurons/config.json $(CC_JSON)
	python scripts/neurons/estimate_pws.py \
	  --checkpoint $(JOINT_CKPT) \
	  --mode generative \
	  --channel-capacity-json $(CC_JSON) \
	  --T $(PWS_GEN_T)

experiments/neurons/pbs_channel_capacity.jobid: experiments/neurons/config.json experiments/neurons/pbs_train.jobid
	qsub \
	  -N channel_capacity \
	  -W depend=afterok:$$(cat experiments/neurons/pbs_train.jobid) \
	  -v SCRIPT_PATH=$(abspath scripts/channel_capacity/channel_capacity.py),SCRIPT_ARGS="$(CC_ARGS)" \
	  scripts/neurons/pbs_submit.sh > $@

experiments/neurons/pbs_pws_generative.jobid: experiments/neurons/config.json experiments/neurons/pbs_channel_capacity.jobid
	qsub \
	  -N neurons_pws_generative \
	  -W depend=afterok:$$(cat experiments/neurons/pbs_channel_capacity.jobid) \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/estimate_pws.py),SCRIPT_ARGS="--checkpoint $(JOINT_CKPT) --mode generative --channel-capacity-json $(abspath $(CC_JSON)) --T $(PWS_GEN_T)" \
	  scripts/neurons/pbs_submit.sh > $@

pbs-neurons-pws-generative: experiments/neurons/pbs_pws_generative.jobid

# Rebuild both paper figures from the committed result JSONs and models.duckdb.
# Runs on a laptop in under a minute; recomputing the results behind them is a separate,
# cluster-sized step (nonlinear-mi, latent-factor-mi, pbs-neurons-*).
figures: reports/figures/ml_pws_fig_1.png reports/figures/figure2.png

# Deliberately does *not* depend on the result JSONs: they are committed, and listing
# them would let `make figures` silently launch 400-epoch training runs to regenerate a
# missing one. figure1.py fails with the list of missing inputs instead.
#
# Nor does it depend on ml-pws-diagram.png below. That PNG is committed and its .svg
# source is often newer, so making it a prerequisite meant `make figures` tried to
# re-export it and failed on any machine without an SVG converter.
reports/figures/ml_pws_fig_1.png: scripts/figure1.py
	python scripts/figure1.py

# Panel (a) of Figure 1, rendered from its SVG source (text in Noto Sans, so install it
# first). The PNG and its vector twin ml-pws-diagram.pdf (printed from the same SVG; figure1.py
# overlays it on the PDF when pypdf is installed) are committed and this rule exists only to refresh it after editing the
# source: `make reports/figures/ml-pws-diagram.png`. Nothing depends on it.
reports/figures/ml-pws-diagram.png: scripts/ml-pws-diagram.svg
	@command -v rsvg-convert >/dev/null || { \
	  echo "rsvg-convert not found. $@ is committed, so this is only needed after editing $<."; \
	  echo "Install librsvg, or export the SVG to PNG at 2x by hand."; \
	  exit 1; }
	rsvg-convert --zoom 2 --output $@ $<

figure2: reports/figures/figure2.png

.PHONY: figure2-sensitivity-table figure2-sensitivity-figure
figure2-sensitivity-table: models.duckdb $(CONVERGENCE_JSON)
	python scripts/neurons/figure2.py \
	  --pws-convergence $(CONVERGENCE_JSON) \
	  --joint-version $(CC_VERSION) \
	  --sensitivity-table reports/tables/figure2_sensitivity.tex

# Install the figure style with pip install "rhdt-mpl[math] @ git+https://github.com/manuel-rhdt/rhdt-mpl".
figure2-sensitivity-figure: models.duckdb $(CONVERGENCE_JSON)
	python scripts/neurons/figure2.py \
	  --pws-convergence $(CONVERGENCE_JSON) \
	  --joint-version $(CC_VERSION) \
	  --sensitivity-figure reports/figures/neurons/figure2_sensitivity.pdf

reports/figures/figure2.png: models.duckdb data/barmovie0113extended.data $(CC_CAPACITY_JSON)
	python scripts/neurons/figure2.py \
	  --db models.duckdb \
	  --data data/barmovie0113extended.data \
	  --cc-grid-dir $(CC_GRID_DIR) \
	  --cc-sweep $(CC_CAPACITY_JSON) \
	  --pws-convergence $(CONVERGENCE_JSON) \
	  --joint-version $(CC_VERSION) \
	  --out reports/figures/figure2.png

# Fast suite: analytic-ground-truth PWS check plus a rebuild of both paper figures from
# the committed results. Seconds, no dataset needed.
test:
	pytest -q

# Neural-estimator benchmarks (minutes) and the end-to-end neuron pipeline, which needs
# data/barmovie0113extended.data.
test-slow:
	pytest -q -m slow
	./tests/test_neurons_scripts.sh

reports/figures/neurons/rates_histogram.png: models.duckdb
	rm -rf reports/figures/neurons
	python scripts/neurons/neuron_figures.py --data data/barmovie0113extended.data  --db models.duckdb --out reports/figures/neurons

# ── Per-neuron LaTeX summary table ─────────────────────────────────────────────
# Firing rate, r_dd, and r_dm / bits-per-spike for the single-neuron and joint
# models. Re-runs each checkpoint to split the joint model's val_loss per neuron.
# --corr-epoch last matches figure2.py's panel B, which reads r_dd/r_dm at each
# model's last logged epoch rather than its best-val_loss checkpoint epoch.
# Overridable:
#   CC_VERSION   joint model version to use (default: 22, see CC_JSON above)
reports/tables/neuron_table.tex: models.duckdb experiments/neurons/config.json scripts/neurons/neuron_table.py
	python scripts/neurons/neuron_table.py \
	  --config experiments/neurons/config.json \
	  --db models.duckdb \
	  --joint-version $(CC_VERSION) \
	  --corr-epoch last \
	  --out $@

neurons-table: reports/tables/neuron_table.tex

# ── Poisson-assumption check ───────────────────────────────────────────────────
# Scatter of across-repeat mean vs. noise variance per neuron, with the
# variance = mean (Poisson) identity line.
reports/figures/neurons/poisson_assumption.pdf: data/barmovie0113extended.data scripts/neurons/poisson_assumption_figure.py
	python scripts/neurons/poisson_assumption_figure.py --data $< --out $@

neurons-poisson-figure: reports/figures/neurons/poisson_assumption.pdf

# ── PWS 1/M convergence figure ─────────────────────────────────────────────────
# estimate_pws.py --mode convergence runs PWS at several particle counts M on the
# joint model's recorded data and writes pws_convergence.json; the figure script
# extrapolates the per-M MI curves to 1/M -> 0. The compute is the long-running
# part, so run it on the cluster via pbs-neurons-pws-convergence, then build the
# figure. Delete the JSON to force a recompute.
#
# Overridable:
#   CONVERGENCE_M_VALUES     particle counts to sweep
#   CONVERGENCE_CKPT         checkpoint glob for the joint sweep (honours CC_VERSION)
#   CONVERGENCE_SINGLE_CKPT  checkpoint glob for the single-neuron sweep
#
# To sweep a specific run, point CONVERGENCE_CKPT at it -- or set CC_VERSION, which
# JOINT_CKPT already follows:
#   make pbs-neurons-pws-convergence CC_VERSION=15
CONVERGENCE_M_VALUES ?=  6000 8000 10000 12000 16000 20000
CONVERGENCE_CKPT     ?= $(JOINT_CKPT)
# Was previously undefined, so the figure target below listed an empty prerequisite and
# never rebuilt when the sweep results changed.
CONVERGENCE_JSON     = experiments/neurons/joint_neurons/version_$(CC_VERSION)/pws_convergence.json
# "neuron_" matches every single-neuron model (neuron_226, ...) but not joint_neurons.
CONVERGENCE_SINGLE_CKPT ?= $(SINGLE_CKPT)

# Cluster compute: submit the M sweep as a PBS job (M values split across ranks).
# The .jobid lives beside the version's results JSON, not in experiments/neurons/, so
# sweeping several versions submits one job each instead of the first one's .jobid
# making every later version look "already submitted".
CONVERGENCE_JOBID    = experiments/neurons/joint_neurons/version_$(CC_VERSION)/pws_convergence.jobid

$(CONVERGENCE_JOBID): scripts/neurons/estimate_pws.py
	@mkdir -p $(@D)
	qsub \
	  -N neurons_pws_convergence_v$(CC_VERSION) \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/estimate_pws.py),SCRIPT_ARGS="--checkpoint $(CONVERGENCE_CKPT) --mode convergence --m-values $(CONVERGENCE_M_VALUES)" \
	  scripts/neurons/pbs_submit.sh > $@

pbs-neurons-pws-convergence: $(CONVERGENCE_JOBID)

# Bias-corrected generative MI *at the experimental stimulus*, for comparison against the
# data-driven estimate (pws-convergence) on the same model.  Both modes then describe the
# same (model, stimulus) pair, so what remains between them is model mismatch rather than
# a difference in stimulus or in SMC bias:
#
#   generative   -- the model samples its own spikes, so it is ground truth by
#                   construction and PWS measures the model's own MI.
#   data-driven  -- the model must account for recorded spikes it only partly predicts,
#                   so the estimate is a lower bound degraded by that mismatch.
#
# Same M sweep + 1/M -> 0 extrapolation as channel-capacity-sweep, but pinned to the
# experimental stimulus via --zeta/--f0-hz instead of the capacity optimum, and written to
# its own file so the two sweeps do not collide.
#
# zeta/f0 are derived from StochasticHarmonicOscillator's own OMEGA_0/TAU -- the stimulus
# prior the data-driven estimate actually uses. 
CC_EXPSTIM_ZETA  := 1.061571
CC_EXPSTIM_F0    := 1.499240
CC_EXPSTIM_JSON  = experiments/neurons/joint_neurons/version_$(CC_VERSION)/pws_generative_convergence_expstim.json

CC_EXPSTIM_ARGS = --checkpoint $(JOINT_CKPT) \
	--mode generative-convergence \
	--zeta $(CC_EXPSTIM_ZETA) --f0-hz $(CC_EXPSTIM_F0) \
	--N $(CC_N) --T $(CC_T) \
	--m-values $(CC_SWEEP_M_VALUES) \
	--output $(abspath $(CC_EXPSTIM_JSON))

neurons-pws-convergence-generative: experiments/neurons/config.json
	python scripts/neurons/estimate_pws.py $(CC_EXPSTIM_ARGS)

# Same version-scoped .jobid idiom as CONVERGENCE_JOBID above.
CONVERGENCE_GENERATIVE_JOBID = experiments/neurons/joint_neurons/version_$(CC_VERSION)/pws_convergence_generative.jobid

$(CONVERGENCE_GENERATIVE_JOBID): experiments/neurons/config.json
	qsub \
	  -N neurons_pws_convergence_generative_v$(CC_VERSION) \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/estimate_pws.py),SCRIPT_ARGS="$(CC_EXPSTIM_ARGS)" \
	  scripts/neurons/pbs_submit.sh > $@

pbs-neurons-pws-convergence-generative: $(CONVERGENCE_GENERATIVE_JOBID)

# Same M sweep for every single-neuron model, writing a pws_convergence.json into
# each experiments/neurons/neuron_*/version_0/. The bias-corrected (1/M -> 0) MI is
# then read from those files by pws_convergence_figure.py, exactly as for the joint
# model. Models are processed sequentially (M values split across ranks per model),
# so size the PBS walltime for ~50 models.
experiments/neurons/pbs_pws_convergence_singles.jobid: scripts/neurons/estimate_pws.py experiments/neurons/config.json
	qsub \
	  -N neurons_pws_convergence_singles \
	  -v SCRIPT_PATH=$(abspath scripts/neurons/estimate_pws.py),SCRIPT_ARGS="--checkpoint $(CONVERGENCE_SINGLE_CKPT) --mode convergence --m-values $(CONVERGENCE_M_VALUES)" \
	  scripts/neurons/pbs_submit.sh > $@

pbs-neurons-pws-convergence-singles: experiments/neurons/pbs_pws_convergence_singles.jobid

# Figure: reads the results JSON (fast, no GPU). The version is in the filename so
# figures for different joint runs coexist instead of overwriting each other; the
# stem selects the version dir, so `make reports/figures/neurons/pws_convergence_v15.pdf`
# works directly, and `make neurons-pws-convergence-figure CC_VERSION=15` is the same build.
CONVERGENCE_FIG = reports/figures/neurons/pws_convergence_v$(CC_VERSION).pdf

reports/figures/neurons/pws_convergence_v%.pdf: experiments/neurons/joint_neurons/version_%/pws_convergence.json scripts/neurons/pws_convergence_figure.py
	python scripts/neurons/pws_convergence_figure.py \
	  --results $< \
	  --max-duration 4.0 \
	  --out $@

neurons-pws-convergence-figure: $(CONVERGENCE_FIG)

# Same figure, same script, for the generative sweeps: those JSONs share the
# M_values/N/results schema, so only the legend label and the duration window differ.
# Generative sweeps run CC_T steps at 100 Hz (= 1 s), not the 4 s of recorded trajectories.
#
# Both are version-scoped the same way as pws_convergence_v%.pdf above: the stem is the
# joint version, so figures from different runs coexist and the phony targets follow
# CC_VERSION.
#
# pws_convergence_generative_expstim_v%.pdf is the model-mismatch comparison: put it beside
# pws_convergence_v%.pdf (same version) and you have the same model on the same stimulus,
# estimated generatively (model is ground truth) vs data-driven (bounded by model mismatch).
# pws_convergence_generative_capacity_v%.pdf is the bias-corrected capacity at the CC optimum,
# from the committed M sweep (channel-capacity-optimum-sweep) that Figure 2c is read from.
GENERATIVE_CONVERGENCE_TMAX  := 1.0
GENERATIVE_CONVERGENCE_FLAGS ?= --min-duration 0.0 \
	--max-duration $(GENERATIVE_CONVERGENCE_TMAX) --fit-step 0.2

CC_EXPSTIM_FIG    = reports/figures/neurons/pws_convergence_generative_expstim_v$(CC_VERSION).pdf
CC_GENERATIVE_FIG = reports/figures/neurons/pws_convergence_generative_capacity_v$(CC_VERSION).pdf

reports/figures/neurons/pws_convergence_generative_expstim_v%.pdf: \
		experiments/neurons/joint_neurons/version_%/pws_generative_convergence_expstim.json \
		scripts/neurons/pws_convergence_figure.py
	python scripts/neurons/pws_convergence_figure.py \
	  --results $< \
	  --label "generative estimate (experimental stimulus)" \
	  $(GENERATIVE_CONVERGENCE_FLAGS) \
	  --out $@

reports/figures/neurons/pws_convergence_generative_capacity_v%.pdf: \
		experiments/neurons/joint_neurons/version_%/pws_generative_convergence_grid_optimum.json \
		scripts/neurons/pws_convergence_figure.py
	python scripts/neurons/pws_convergence_figure.py \
	  --results $< \
	  --label "generative estimate (capacity optimum)" \
	  $(GENERATIVE_CONVERGENCE_FLAGS) \
	  --out $@

neurons-pws-convergence-generative-figure: $(CC_EXPSTIM_FIG)
neurons-pws-convergence-capacity-figure:   $(CC_GENERATIVE_FIG)

# Per-neuron bias-correction figures: one figure per single-neuron model, each read
# from that model's pws_convergence.json (produced by pbs-neurons-pws-convergence-singles).
# Override CONVERGENCE_FIG_FLAGS to pass e.g. --max-duration / --fit-step.
CONVERGENCE_FIG_FLAGS ?= --max-duration 4.0
SINGLE_CONVERGENCE_FIGURES := $(foreach n,$(NEURONS),reports/figures/neurons/pws_convergence_neuron_$(n).pdf)

reports/figures/neurons/pws_convergence_neuron_%.pdf: experiments/neurons/neuron_%/version_0/pws_convergence.json scripts/neurons/pws_convergence_figure.py
	python scripts/neurons/pws_convergence_figure.py \
	  --results $< \
	  --out $@ \
	  $(CONVERGENCE_FIG_FLAGS)

neurons-pws-convergence-singles-figure: $(SINGLE_CONVERGENCE_FIGURES)
