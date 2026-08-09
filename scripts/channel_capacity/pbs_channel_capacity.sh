#!/bin/bash

#PBS -N channel_cap
#PBS -J 0-49
#PBS -lselect=1:ncpus=4
#PBS -q highcpu_test
#PBS -o pbs_logs/
#PBS -j oe

source ~/.bashrc
conda activate pyenv

cd $PBS_O_WORKDIR

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

NEURON_ID=$PBS_ARRAY_INDEX
MODEL_URL="https://s3.eu-central-003.backblazeb2.com/rhdt-research-data/neurons/neuron_${NEURON_ID}/best.ckpt"
OUTPUT_DIR="experiments/channel_capacity/neuron_${NEURON_ID}"

echo "Neuron: $NEURON_ID"
echo "Model URL: $MODEL_URL"
echo "Output dir: $OUTPUT_DIR"

python scripts/channel_capacity/channel_capacity.py \
    --model-url "$MODEL_URL" \
    --output-dir "$OUTPUT_DIR" \
    --n-sos 2 \
    --N 2048 \
    --M 256 \
    --T 50 \
    --n-calls 100 \
    --seed 1234
