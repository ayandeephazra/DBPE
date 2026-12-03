import argparse
import time
import torch
from transformers import AutoTokenizer


def chunk_tokens_from_file(file_path, chunk_size):
    # 1. Load GPT-2 tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Start the high-resolution timer
    start_time = time.perf_counter()

    # 2. Read the entire text file and tokenize into one continuous ID list
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    # Encode without truncation so all ~711k tokens are preserved
    all_token_ids = tokenizer.encode(text)
    total_tokens = len(all_token_ids)

    # 3. Slice the token list into chunks of size `chunk_size`
    chunks = [
        torch.tensor(all_token_ids[i : i + chunk_size])
        for i in range(0, total_tokens, chunk_size)
    ]

    # Stop the timer
    exec_time = time.perf_counter() - start_time

    print(f"Total tokens: {total_tokens:,}")
    print(f"Chunk size:   {chunk_size}")
    print(f"Total chunks: {len(chunks):,}")
    print(f"Total exec time: {exec_time:.4f} seconds")

    return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tokenize a text file and split into fixed-size token chunks."
    )
    parser.add_argument("file", type=str, help="Path to the input .txt file")
    parser.add_argument(
        "chunk_size", type=int, help="Number of tokens per chunk (e.g., 256)"
    )

    args = parser.parse_args()
    chunk_tokens_from_file(args.file, args.chunk_size)

