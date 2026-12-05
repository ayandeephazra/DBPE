module purge
module load CUDA/13.0.0
module load GCC
module load OpenMPI
nvcc -O3 -std=c++17 --expt-extended-lambda -gencode arch=compute_80,code=sm_80 -Iexternals/cccl/libcudacxx/include -Iexternals/cccl/cub -Iexternals/cccl/thrust -Iexternals/cuCollections/include mpi_bpe.cu -o mpi_bpe -L/sw/eb/sw/OpenMPI/5.0.10-GCC-15.2.0/lib -lmpi
#nvcc -O3 -std=c++17 --expt-extended-lambda -arch=sm_80 -Iexternals/cccl/libcudacxx/include -Iexternals/cccl/cub -Iexternals/cccl/thrust -Iexternals/cuCollections/include mpi_bpe.cu -o mpi_bpe -L/sw/eb/sw/OpenMPI/5.0.10-GCC-15.2.0/lib -lmpi
