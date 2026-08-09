#!/bin/bash

#PBS -N ML_MI
#PBS -lselect=1:ncpus=18
#PBS -lwalltime=2:00:00
#PBS -q highcore_test
#PBS -o pbs_logs/
#PBS -e pbs_logs/

# Array size must match: make -s print-PBS_N_JOBS

source ~/.bashrc
conda activate pyenv

export OMP_NUM_THREADS=18
export MKL_NUM_THREADS=18

cd $PBS_O_WORKDIR

TARGETS=($(make -s --no-print-directory print-PBS_TARGETS))
make "${TARGETS[$PBS_ARRAY_INDEX]}"
