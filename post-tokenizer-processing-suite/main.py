from pathlib import Path
from tokenizers import Tokenizer
from tqdm import tqdm
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def prepare_dataset(tokenizer: Tokenizer, dataset_path: Path, token_limit: int, output_path: Path):
    """
    Reads a dataset, tokenizes line by line, and writes out a new file capped at token_limit.
    """
    if not dataset_path.exists():
        logger.warning(f"Dataset not found: {dataset_path}")
        return None

    os.makedirs(output_path.parent, exist_ok=True)

    total_lines = 0
    total_tokens = 0
    unk_tokens = 0

    unk_token_id = tokenizer.get_vocab().get("<unk>")
    if unk_token_id is None:
        logger.error("'<unk>' token not found in tokenizer vocabulary!")
        return None

    logger.info(f"Processing '{dataset_path.name}' (limit {token_limit:,} tokens)...")

    with open(dataset_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc=f"Preparing {dataset_path.stem}"):
            encoded = tokenizer.encode(line)
            line_tokens = len(encoded.ids)

            if total_tokens + line_tokens > token_limit:
                # Only write if we haven’t crossed the budget
                break

            fout.write(line)
            total_tokens += line_tokens
            total_lines += 1
            unk_tokens += encoded.ids.count(unk_token_id)

    logger.info(
        f"✅ Saved capped dataset to {output_path} "
        f"(Lines: {total_lines:,}, Tokens: {total_tokens:,}, UNKs: {unk_tokens:,})"
    )

    return {
        "Output File": str(output_path),
        "Total Lines": total_lines,
        "Total Tokens": total_tokens,
        "Unknown Tokens": unk_tokens,
        "Unknown Token %": f"{(unk_tokens / total_tokens * 100) if total_tokens else 0:.4f}%",
    }

def print_results(dataset_name: str, results: dict):
    """Pretty print the stats."""
    print("\n" + "="*80)
    print(f"PREPARED DATASET RESULTS")
    print(f"  Dataset:   {dataset_name}")
    print("="*80)
    for key, value in results.items():
        if isinstance(value, int):
            print(f"  {key:<25}: {value:,}")
        else:
            print(f"  {key:<25}: {value}")
    print("="*80 + "\n")

def main():
    base_dir = Path("..")
    output_dir = base_dir / "prepared_data"

    datasets = {
        "English": (base_dir / "datasets" / "english_datasets" / "deduplicated.txt", 1_500_000_000),
        "Telugu":  (base_dir / "datasets" / "telugu_datasets" / "deduplicated.txt", 1_000_000_000),
        "Nepali":  (base_dir / "datasets" / "nepali_datasets" / "deduplicated.txt",   500_000_000),
    }

    tokenizers = {
        "BPE": base_dir / "tokenizer-suite" / "tokenizer_multilingual_bpe_v3" / "tokenizer.json",
    }

    for tokenizer_name, tokenizer_path in tokenizers.items():
        if not tokenizer_path.exists():
            logger.warning(f"Tokenizer file not found for '{tokenizer_name}'. Skipping.")
            continue

        logger.info(f"Loading tokenizer: '{tokenizer_name}' from {tokenizer_path}")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

        for dataset_name, (dataset_path, token_limit) in datasets.items():
            output_path = output_dir / f"{dataset_name.lower()}.txt"
            results = prepare_dataset(tokenizer, dataset_path, token_limit, output_path)
            if results:
                print_results(dataset_name, results)

if __name__ == "__main__":
    main()
