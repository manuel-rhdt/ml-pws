#!/bin/bash
#PBS -lselect=1:ncpus=4:mpiprocs=1
#PBS -lplace=free
#PBS -q highcpu_test
#PBS -N neurons_job
#PBS -o pbs_logs/
#PBS -e pbs_logs/

set -e

export PATH=$PBS_O_PATH
export PYTHON=$(which python)

: "${SCRIPT_PATH:?SCRIPT_PATH must be set}"


# PBS sets NCPUS to the ncpus of the job's chunk, so the thread count follows
# whatever -lselect the job was submitted with instead of drifting out of sync
# with it. Falls back to 8 when run outside PBS.
export OMP_NUM_THREADS=${NCPUS:-8}
export MKL_NUM_THREADS=$OMP_NUM_THREADS

echo "Python:            $($PYTHON --version)"
echo "Script:            $SCRIPT_PATH"
echo "Args:              ${SCRIPT_ARGS:-<none>}"
echo "Working directory: $PBS_O_WORKDIR"
echo "OMP_NUM_THREADS:   $OMP_NUM_THREADS (NCPUS=${NCPUS:-unset})"
echo ""

# echo mpiexec --map-by socket --bind-to socket --wdir $PBS_O_WORKDIR $PYTHON $SCRIPT_PATH $SCRIPT_ARGS
# mpiexec --map-by socket --bind-to socket --wdir $PBS_O_WORKDIR $PYTHON $SCRIPT_PATH $SCRIPT_ARGS
mpiexec --bind-to none --wdir $PBS_O_WORKDIR $PYTHON $SCRIPT_PATH $SCRIPT_ARGS


echo ""
echo "Done."
