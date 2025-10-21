import hashlib
import re
from pathlib import Path
import logging
from tqdm import tqdm

# --- Setup basic logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_text_hash(text: str) -> str:
    """Creates a unique MD5 hash for a given string after normalization."""
    # Normalize by lowercasing, stripping leading/trailing whitespace, and standardizing internal spaces
    normalized = re.sub(r'\s+', ' ', text.strip().lower())
    # Encode to bytes and create the hash
    return hashlib.md5(normalized.encode('utf-8')).hexdigest()

def deduplicate_file(input_path: Path, output_path: Path):
    """
    Reads an input file, removes duplicate lines, and writes the unique lines to an output file.
    
    Args:
        input_path (Path): The path to the source text file.
        output_path (Path): The path where the deduplicated text file will be saved.
    """
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        return

    logger.info(f"Starting deduplication of '{input_path.name}'...")
    
    # This set will store the hashes of lines we've already seen
    seen_hashes = set()
    lines_read = 0
    lines_written = 0

    try:
        # First, get the total number of lines for the progress bar
        logger.info("Counting total lines for progress bar...")
        total_lines = sum(1 for _ in open(input_path, 'r', encoding='utf-8'))
        logger.info(f"Found {total_lines:,} lines in the input file.")

        # Open both files securely
        with open(input_path, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            
            for line in tqdm(infile, total=total_lines, desc="Deduplicating"):
                lines_read += 1
                line_hash = get_text_hash(line)
                
                # If we haven't seen this hash before, it's a unique line
                if line_hash not in seen_hashes:
                    # Add the new hash to our set of seen hashes
                    seen_hashes.add(line_hash)
                    # Write the original line to the output file
                    outfile.write(line)
                    lines_written += 1

        logger.info("Deduplication complete!")
        logger.info(f"Total lines read: {lines_read:,}")
        logger.info(f"Unique lines written: {lines_written:,}")
        reduction = lines_read - lines_written
        reduction_percent = (reduction / lines_read * 100) if lines_read > 0 else 0
        logger.info(f"Removed {reduction:,} duplicate lines ({reduction_percent:.2f}% reduction).")

    except Exception as e:
        logger.error(f"An error occurred during deduplication: {e}")
        

if __name__ == "__main__":
    
    base_dir = Path("..") / "datasets"
    nepali_base_dir = base_dir  / "nepali_datasets"

    input_file = nepali_base_dir / "nepali_preprocessed.txt"

    # The file where the clean, unique lines will be saved
    output_file = nepali_base_dir / "deduplicated.txt"
    
    # --- Run the deduplication process ---
    deduplicate_file(input_file, output_file)
    
    logger.info(f"Deduplication process finished. Clean file saved to: {output_file}")