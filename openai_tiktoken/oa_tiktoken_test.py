import argparse
import time
import tiktoken


def benchmark_tiktoken(file_path, chunk_size, num_threads):
    enc = tiktoken.get_encoding("gpt2")
    with open(file_path, "rb") as file:
        raw_bytes = file.read()

    text_chunks = [
        raw_bytes[i : i + chunk_size].decode("utf-8", errors="replace")
        for i in range(0, len(raw_bytes), chunk_size)
    ]

    start_time = time.perf_counter()
    encoded_ids = enc.encode_batch(
        text_chunks,
        num_threads=num_threads,
        disallowed_special=(),
    )
    exec_time_ms = (time.perf_counter() - start_time) * 1000.0
    
    print(f"Time taken: {exec_time_ms:.4f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=str)
    parser.add_argument("chunk_size", type=int)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    benchmark_tiktoken(args.file, args.chunk_size, args.threads)

