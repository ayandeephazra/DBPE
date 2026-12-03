# OpenAI tiktoken - not available on Grace modules, use pip

pip install tiktoken
module purge
module load  GCC/11.3.0  OpenMPI/4.1.4
module load  GROMACS/2023.1
export HF_HOME=/scratch/user/ahazra2/hf_cache
export TRANSFORMERS_CACHE=/scratch/user/ahazra2/hf_cache
