from pathlib import Path
from tqdm import tqdm

def count_words(dataset_path: Path):
    """
    Counts whitespace-separated words and lines in a dataset file.
    """
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return None

    total_lines = 0
    total_words = 0
    total_chars = 0

    # First, count total lines for tqdm
    with open(dataset_path, "r", encoding="utf-8") as f:
        for _ in f:
            total_lines += 1
    
    # Now read again with tqdm
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_lines, desc=f"Counting words in {dataset_path.stem}"):
            total_words += len(line.split())
            total_chars += len(line)

    return {
        "Total Lines": total_lines,
        "Total Characters": total_chars,
        "Total Words": total_words,
        "Avg Words/Line": total_words / total_lines if total_lines > 0 else 0,
        "Avg Chars/Word": total_chars / total_words if total_words > 0 else 0
    }


if __name__ == "__main__":
    base_dir = Path("..")
    # dataset = base_dir / "datasets" / "english_datasets" / "deduplicated.txt"
    telugu = base_dir / "datasets" / "telugu_datasets" / "sangraha_tel_big_new.txt"
    # nepali = base_dir / "datasets" / "nepali_datasets" / "deduplicated.txt"

    # results = count_words(dataset)
    # if results:
    #     print("\nEnglish Word Count Results")
    #     print("="*40)
    #     for k, v in results.items():
    #         print(f"{k:<20}: {v:,}" if isinstance(v, int) else f"{k:<20}: {v:.2f}")
            
    results = count_words(telugu)
    if results:
        print("\nTelugu Word Count Results")
        print("="*40)
        for k, v in results.items():
            print(f"{k:<20}: {v:,}" if isinstance(v, int) else f"{k:<20}: {v:.2f}")
            
    # results = count_words(nepali)
    # if results:
    #     print("\n Nepali Word Count Results")
    #     print("="*40)
    #     for k, v in results.items():
    #         print(f"{k:<20}: {v:,}" if isinstance(v, int) else f"{k:<20}: {v:.2f}")
