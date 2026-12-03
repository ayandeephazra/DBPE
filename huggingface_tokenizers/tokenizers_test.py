import argparse
import time
from transformers import AutoTokenizer


def read_in_batches(file_path, batch_size):
    """Generator that reads a text file and yields lists of lines of size `batch_size`."""
    batch = []
    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            clean_line = line.strip()
            if clean_line:  # Skip empty lines
                batch.append(clean_line)
                if len(batch) == batch_size:
                    yield batch
                    batch = []
        # Yield any remaining lines that didn't fill a complete batch
        if batch:
            yield batch


def tokenize_file(file_path, batch_size, max_length=1024):
    # 1. Load GPT-2 tokenizer and configure padding
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Start the high-resolution timer
    start_time = time.perf_counter()
    total_batches = 0

    # 2. Process the file batch by batch
    for batch_idx, text_batch in enumerate(
        read_in_batches(file_path, batch_size)
    ):
        encoded_batch = tokenizer(
            text_batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        total_batches += 1
        print(
            f"Batch {batch_idx + 1} | Tensor Shape: {encoded_batch['input_ids'].shape}"
        )

    # Stop the timer and calculate elapsed time
    exec_time = time.perf_counter() - start_time
    print(f"\nProcessed {total_batches} batches.")
    print(f"Total exec time: {exec_time:.4f} seconds")

    return exec_time


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tokenize a text file in batches using GPT-2."
    )
    parser.add_argument("file", type=str, help="Path to the input .txt file")
    parser.add_argument(
        "batch_size", type=int, help="Number of lines per batch"
    )

    args = parser.parse_args()
    tokenize_file(args.file, args.batch_size)

