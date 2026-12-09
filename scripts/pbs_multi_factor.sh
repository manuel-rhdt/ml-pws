#!/bin/bash
# One multi-factor pilot target per job. Submit from the repository root:
#   qsub -v TARGET=experiments/multi_factor_pilot/rank3.json scripts/pbs_multi_factor.sh
#PBS -N multi_factor
#PBS -q highcpu_test
#PBS -l select=1:ncpus=4:mem=8gb
#PBS -l walltime=01:00:00
#PBS -j oe
#PBS -o pbs_logs/

set -e
: "${TARGET:?TARGET must be set}"

# Hard cap on virtual memory (kB), in case the scheduler does not enforce mem=
ulimit -v 16000000

source /data/clusterusers/reinhardt/miniforge3/etc/profile.d/conda.sh
conda activate pyenv
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1

cd "$PBS_O_WORKDIR"
make "$TARGET"
