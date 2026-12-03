import argparse
import time
from transformers import AutoTokenizer


def benchmark_hf_tokenizer(file_path, chunk_size):
    # 1. Load GPT-2 fast tokenizer (Rust-backed)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # 2. Read file as raw bytes to match the CUDA program's byte-level slicing
    with open(file_path, "rb") as file:
        raw_bytes = file.read()

    total_bytes = len(raw_bytes)

    # Slice into chunks of `chunk_size` bytes BEFORE running BPE merges
    # (711,331 bytes / 256 = 2,779 chunks)
    text_chunks = [
        raw_bytes[i : i + chunk_size].decode("utf-8", errors="replace")
        for i in range(0, total_bytes, chunk_size)
    ]

    print(f"Total initial bytes: {total_bytes:,}")
    print(f"Chunk size:          {chunk_size}")
    print(f"Total chunks:        {len(text_chunks):,}")

    # 3. Time the Hugging Face BPE tokenization across all chunks
    start_time = time.perf_counter()

    # Passing the full list lets Hugging Face's Rust backend parallelize across CPU cores
    encoded = tokenizer(
        text_chunks,
        padding=False,
        truncation=False,
        add_special_tokens=False,
    )

    exec_time_ms = (time.perf_counter() - start_time) * 1000.0
    total_merged_tokens = sum(len(ids) for ids in encoded["input_ids"])
    throughput = total_bytes / (exec_time_ms / 1000.0)

    print(f"Total merged tokens: {total_merged_tokens:,}")
    print(f"HF CPU exec time:    {exec_time_ms:.4f} ms")
    print(f"HF CPU throughput:   {throughput:,.0f} initial bytes/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark Hugging Face GPT-2 tokenizer using byte-chunking."
    )
    parser.add_argument("file", type=str, help="Path to the input .txt file")
    parser.add_argument(
        "chunk_size", type=int, help="Bytes per chunk (e.g., 256)"
    )

    args = parser.parse_args()
    benchmark_hf_tokenizer(args.file, args.chunk_size)

