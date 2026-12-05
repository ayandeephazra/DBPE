#!/bin/bash

#SBATCH --job-name=mpi_bpe_correctness
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=mpi_bpe_correctness_%j.out
#SBATCH --error=mpi_bpe_correctness_%j.err

set -e

module purge
module load GCC/13.2.0
module load OpenMPI/4.1.6
module load CUDA/13.0.0

cd "$SLURM_SUBMIT_DIR"

# experiment parameters
CHUNK_SIZE=8192
INPUT_FILE="data/input/pride_and_prejudice.txt"

# remove output files from previous experiments
rm -f mpi_tokens_1.txt mpi_tokens_2.txt

# test with 1 MPI process and 1 GPU
echo "========================================"
echo "Running with 1 MPI process"
echo "========================================"

mpirun -np 1 ./mpi_bpe "$CHUNK_SIZE" "$INPUT_FILE"

# test with 2 MPI processes and 2 GPUs
echo "========================================"
echo "Running with 2 MPI processes"
echo "========================================"

mpirun -np 2 ./mpi_bpe "$CHUNK_SIZE" "$INPUT_FILE"

# verify output files exist and are nonempty
if [[ ! -s mpi_tokens_1.txt || ! -s mpi_tokens_2.txt ]]; then
    echo "ERROR: Missing or empty output files."
    exit 1
fi

# compare number of final tokens
echo "========================================"
echo "Comparing token counts"
echo "========================================"

wc -l mpi_tokens_1.txt mpi_tokens_2.txt

# compare checksums
echo "========================================"
echo "Comparing checksums"
echo "========================================"

sha256sum mpi_tokens_1.txt mpi_tokens_2.txt

# compare actual token IDs
echo "========================================"
echo "Correctness test"
echo "========================================"

if cmp -s mpi_tokens_1.txt mpi_tokens_2.txt; then
    echo "PASS: Both implementations produce identical tokens."
else
    echo "FAIL: Token sequences are different."
    diff -u mpi_tokens_1.txt mpi_tokens_2.txt | head -n 50
    exit 1
fi