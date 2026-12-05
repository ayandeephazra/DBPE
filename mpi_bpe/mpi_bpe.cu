#include <mpi.h>
#include <string>
#include <fstream>
#include <iterator>
#include <climits>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>

#define main gputok_original_main
#include "gputok_blockbpe_optimized.cu"
#undef main

int main(int argc, char *argv[]){
    MPI_Init(&argc, &argv);

    int myrank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    // checking arguments
    if(argc != 3){
        if(myrank == 0){
            std::cout<<"Make sure to include initial chunk size and path to the input file."<<std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    int chunk_size = std::stoi(argv[1]);
    std::string input_file_path = argv[2];

    if(chunk_size <= 0){
        if(myrank == 0){
            std::cout << "Make sure chunk size is > 0." << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    // need to organize processes so that 1 process = 1 GPU
    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);

    int node_rank, node_size;
    MPI_Comm_rank(node_comm, &node_rank);
    MPI_Comm_size(node_comm, &node_size);

    int num_gpus;
    cudaError_t status = cudaGetDeviceCount(&num_gpus);

    // make sure we have enough gpus
    if(status != cudaSuccess || num_gpus == 0){
        std::cout << "No accessible GPUs." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if(num_gpus > 1 && node_size > num_gpus){
        std::cerr <<"Not enough GPUs." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int device = (num_gpus == 1) ? 0 : node_rank;
    status = cudaSetDevice(device);

    MPI_Comm_free(&node_comm);

    // read in input dataset
    std::string input_dataset;
    int num_input_bytes = 0;

    if(myrank == 0){
        std::ifstream file(input_file_path, std::ios::binary);

        if(!file.is_open()){
            std::cout << "Unable to open input file" << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        input_dataset.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        num_input_bytes = static_cast<int>(input_dataset.size());
    }

    //MPI_Bcast(&num_input_bytes, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> sendcounts;
    std::vector<int> displs;

    if(myrank == 0){
        sendcounts.resize(p);
        displs.resize(p);

        // calculate the number of chunks

        int num_total_chunks = num_input_bytes / chunk_size + (num_input_bytes % chunk_size != 0);
        int chunks_per_process = num_total_chunks / p;
        int leftover_chunks = num_total_chunks % p;

        int current_chunk = 0;
        for(int i = 0; i < p; i++){
            int assigned_chunks = chunks_per_process;

            if(i < leftover_chunks) assigned_chunks++;

            int start = std::min(current_chunk * chunk_size, num_input_bytes);
            current_chunk += assigned_chunks;
            int end = std::min(current_chunk * chunk_size, num_input_bytes);

            sendcounts[i] = static_cast<int>(end - start);
            displs[i] = static_cast<int>(start);
        }
    }

    int num_local_bytes = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();


    MPI_Scatter(sendcounts.data(), 1, MPI_INT, &num_local_bytes, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // distribute each portion of dataset to each process
    std::string local_string(num_local_bytes, '\0');
    MPI_Scatterv(input_dataset.data(), sendcounts.data(), displs.data(), MPI_CHAR, local_string.data(),num_local_bytes, MPI_CHAR, 0, MPI_COMM_WORLD);


    std::string merges_path = "data/gpt2_tokenizer/merges.txt";
    ByteEncoder encoder;
    BPEVocab vocab;

    build_vocab_and_merges(merges_path, vocab, encoder);
    std::vector<int> local_tokens = encode_text_to_tokens(local_string, encoder, vocab);
    int num_local_tokens = static_cast<int>(local_tokens.size());

    int num_local_chunks = num_local_tokens / chunk_size;
    if(num_local_tokens % chunk_size != 0) num_local_chunks++;
    
    std::vector<int> chunk_offsets(num_local_chunks);
    std::vector<int> chunk_lengths(num_local_chunks);

    int max_chunk_length = 0;
    for(int i = 0; i < num_local_chunks; i++){
        int offset = i * chunk_size;
        int length = std::min(chunk_size, num_local_tokens - offset);

        chunk_offsets[i] = offset;
        chunk_lengths[i] = length;
        max_chunk_length = std::max(max_chunk_length, length);
    }


    std::size_t num_pairs = vocab.cpu_pairs.size();
    std::size_t capacity = 2 * num_pairs;
    PairKey empty_key = std::numeric_limits<PairKey>::max();
    PairVal empty_val = std::numeric_limits<PairVal>::max();

    DevicePairMap d_map{
        cuco::extent<std::size_t>{capacity},
        cuco::empty_key{empty_key},
        cuco::empty_value{empty_val}
    };

    std::vector<cuco::pair<PairKey, PairVal>> cpu_pairs;
    cpu_pairs.reserve(num_pairs);
    for(const auto& entry : vocab.cpu_pairs){
        cpu_pairs.emplace_back(
            entry.first,
            pack_val(entry.second)
        );
    }

    cuco::pair<PairKey, PairVal>* gpu_pairs = nullptr;
    cudaMalloc(&gpu_pairs, num_pairs * sizeof(cuco::pair<PairKey, PairVal>));
    cudaMemcpy(gpu_pairs, cpu_pairs.data(), num_pairs * sizeof(cuco::pair<PairKey, PairVal>), cudaMemcpyHostToDevice);

    d_map.insert(gpu_pairs, gpu_pairs + num_pairs);

    cudaDeviceSynchronize();

    cudaFree(gpu_pairs);

    DevicePairMapRef d_map_ref = d_map.ref(cuco::find);

    std::vector<int> final_tokens;
    if(num_local_chunks > 0){
        int* init_tokens = nullptr;
        int* fin_tokens = nullptr;
        int* offsets = nullptr;
        int* lengths = nullptr;
        int* fin_lengths = nullptr;

        cudaMalloc(&init_tokens, num_local_tokens * sizeof(int));
        cudaMalloc(&fin_tokens, num_local_tokens * sizeof(int));
        cudaMalloc(&offsets, num_local_chunks * sizeof(int));
        cudaMalloc(&lengths, num_local_chunks * sizeof(int));
        cudaMalloc(&fin_lengths, num_local_chunks * sizeof(int));

        cudaMemcpy(init_tokens, local_tokens.data(), num_local_tokens * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(offsets, chunk_offsets.data(), num_local_chunks * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(lengths, chunk_lengths.data(), num_local_chunks * sizeof(int), cudaMemcpyHostToDevice);

        int grid_size = num_local_chunks;
        int block_size = BLOCK_SIZE;
        std::size_t num_shared_bytes = 2 * static_cast<std::size_t>(max_chunk_length) * sizeof(int);
        status = cudaFuncSetAttribute(bpe_merge_kernel_blockbpe, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(num_shared_bytes));

        bpe_merge_kernel_blockbpe<<<grid_size, block_size, num_shared_bytes>>>(
            d_map_ref, init_tokens, offsets, lengths, fin_tokens, fin_lengths, max_chunk_length);

        status = cudaDeviceSynchronize();

        std::vector<int> output_tokens(num_local_tokens);
        std::vector<int> output_lengths(num_local_chunks);

        cudaMemcpy(output_tokens.data(), fin_tokens, num_local_tokens * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(output_lengths.data(), fin_lengths, num_local_chunks * sizeof(int), cudaMemcpyDeviceToHost);

        for(int i = 0; i < num_local_chunks; i++){
            int off = chunk_offsets[i];
            int lng = output_lengths[i];

            final_tokens.insert(final_tokens.end(), output_tokens.begin() + off, output_tokens.begin() + off + lng);
        }

        cudaFree(init_tokens);
        cudaFree(fin_tokens);
        cudaFree(offsets);
        cudaFree(lengths);
        cudaFree(fin_lengths);
    }

    int num_final_local_tokens = static_cast<int>(final_tokens.size());
    std::vector<int> recvcounts;
    std::vector<int> recvdispls;

    if(myrank == 0){
        recvcounts.resize(p);
        recvdispls.resize(p);
    }

    MPI_Gather(&num_final_local_tokens, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    int num_total_final_tokens = 0;

    if(myrank == 0){
        for(int i = 0; i < p; i++){
            recvdispls[i] = num_total_final_tokens;
            num_total_final_tokens += recvcounts[i];
        }
    }

    std::vector<int> global_final_tokens;
    if(myrank == 0) global_final_tokens.resize(num_total_final_tokens);
    MPI_Gatherv(final_tokens.data(), num_final_local_tokens, MPI_INT, global_final_tokens.data(), recvcounts.data(), recvdispls.data(), MPI_INT, 0, MPI_COMM_WORLD);

    double local_time = MPI_Wtime() - start_time;
    double total_time = 0.0;
    MPI_Reduce(&local_time, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if(myrank == 0){
        std::cout << "Number of processes: " << p << std::endl;
        std::cout << "Chunk size: " << chunk_size << std::endl;
        std::cout << "Execution time: " << total_time << " seconds" << std::endl;
        std::cout << "Initial tokens: " << num_input_bytes << std::endl;
        std::cout << "Final tokens: " << global_final_tokens.size() << std::endl;

        std::string output_path = "mpi_tokens_" + std::to_string(p) + ".txt";
        std::ofstream output_file(output_path);
        for(int token : global_final_tokens){
            output_file << token << '\n';
        }
    }

    MPI_Finalize();
}