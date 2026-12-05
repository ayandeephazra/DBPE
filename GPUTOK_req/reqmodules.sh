module purge
module load GCC/13.3.0 OpenMPI/5.0.3
module load  PyTorch
module load  R/4.4.2
module load Transformers/4.55.0
module load Arrow/17.0.0
pip install --user --no-deps --force-reinstall "datasets==3.6.0"
export HF_HOME=/scratch/user/ahazra2/hf_cache
export TRANSFORMERS_CACHE=/scratch/user/ahazra2/hf_cache
