import re
import unicodedata
from pathlib import Path
from tqdm import tqdm
from transformers import BertTokenizerFast

# --- Configuration ---
base_dir = Path("..") / "datasets"
english_base_dir = base_dir / "english_datasets"

files_to_process = [
    {
        "path": english_base_dir / "expository_prose_100M.txt",
        "limit": 85_000_000
    },
    {
        "path": english_base_dir / "falcon_subset.txt",
        "limit": 600_000_000
    },
    {
        "path": english_base_dir / "gutenberg.txt",
        "limit": 350_000_000
    },
    {
        "path": english_base_dir / "wiki_fast.txt",
        "limit": 1_000_000_000
    }
]

output_dir = base_dir / "english_datasets"
output_dir.mkdir(exist_ok=True)
cleaned_output_file = output_dir / "cleaned.txt"

def clean_and_normalize_text(text: str) -> str:
    """
    Applies cleaning and normalization while preserving paragraph structure.
    """
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove references/citations in square brackets
    text = re.sub(r'\[.*?\]', '', text)
    
    # Unicode normalization
    text = unicodedata.normalize('NFC', text)
    
    # Normalize whitespace within lines but preserve paragraph breaks
    # Step 1: Normalize spaces and tabs within lines
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Step 2: Normalize paragraph breaks (multiple newlines -> double newline)
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # 3+ newlines -> 2 newlines
    text = re.sub(r'\n[ \t]+\n', '\n\n', text)      # newlines with only spaces -> clean break
    
    # Step 3: Clean up leading/trailing whitespace on each line
    lines = text.split('\n')
    cleaned_lines = [line.strip() for line in lines]
    
    # Step 4: Reconstruct text, preserving empty lines (paragraph breaks)
    text = '\n'.join(cleaned_lines)
    
    # Step 5: Remove excessive blank lines at start/end
    text = text.strip()
    
    return text

def split_into_paragraphs(text: str) -> list:
    """
    Split text into paragraphs, preserving structure.
    """
    # Split on double newlines (paragraph breaks)
    paragraphs = re.split(r'\n\n+', text)
    
    # Clean each paragraph and filter empty ones
    clean_paragraphs = []
    for para in paragraphs:
        para = para.strip()
        if para and len(para) > 10:  # Filter very short paragraphs
            clean_paragraphs.append(para)
    
    return clean_paragraphs

def create_clean_corpus_with_limits():
    """
    Processes files in chunks while preserving paragraph structure.
    """
    print("--- Starting Corpus Cleaning with Paragraph Preservation ---")
    print(f"Output will be saved to: {cleaned_output_file}")

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    total_tokens_written = 0

    with open(cleaned_output_file, 'w', encoding='utf-8') as outfile:
        for file_info in files_to_process:
            path = file_info["path"]
            limit = file_info["limit"]
            
            if not path.exists():
                print(f"\nWarning: File not found at {path}. Skipping.")
                continue

            print(f"\nProcessing file: {path.name} (limit: {limit:,} tokens)")
            
            tokens_taken_from_file = 0
            
            # Process in larger chunks to preserve paragraph context
            chunk_size = 50000  # characters per chunk
            
            with open(path, 'r', encoding='utf-8', errors='ignore') as infile:
                with tqdm(total=limit, unit=' tokens', desc=path.name) as pbar:
                    
                    buffer = ""
                    
                    while tokens_taken_from_file < limit:
                        # Read chunk
                        chunk = infile.read(chunk_size)
                        if not chunk:  # End of file
                            break
                        
                        buffer += chunk
                        
                        # Find last complete paragraph in buffer
                        last_para_end = buffer.rfind('\n\n')
                        
                        if last_para_end == -1:
                            # No complete paragraph found, continue reading
                            continue
                        
                        # Split into complete and incomplete parts
                        complete_text = buffer[:last_para_end + 2]  # Include the \n\n
                        buffer = buffer[last_para_end + 2:]  # Keep remainder
                        
                        # Clean the complete text
                        cleaned_text = clean_and_normalize_text(complete_text)
                        
                        if not cleaned_text.strip():
                            continue
                        
                        # Split into paragraphs
                        paragraphs = split_into_paragraphs(cleaned_text)
                        
                        # Process each paragraph
                        for paragraph in paragraphs:
                            if tokens_taken_from_file >= limit:
                                break
                            
                            # Count tokens
                            token_ids = tokenizer.encode(paragraph, add_special_tokens=False)
                            num_tokens = len(token_ids)
                            
                            # Check if adding this paragraph exceeds limit
                            if tokens_taken_from_file + num_tokens > limit:
                                break
                            
                            # Write paragraph with proper spacing
                            outfile.write(paragraph + '\n\n')
                            
                            tokens_taken_from_file += num_tokens
                            total_tokens_written += num_tokens
                            pbar.update(num_tokens)
                    
                    # Process remaining buffer
                    if buffer.strip() and tokens_taken_from_file < limit:
                        cleaned_buffer = clean_and_normalize_text(buffer)
                        if cleaned_buffer.strip():
                            paragraphs = split_into_paragraphs(cleaned_buffer)
                            for paragraph in paragraphs:
                                if tokens_taken_from_file >= limit:
                                    break
                                
                                token_ids = tokenizer.encode(paragraph, add_special_tokens=False)
                                num_tokens = len(token_ids)
                                
                                if tokens_taken_from_file + num_tokens > limit:
                                    break
                                
                                outfile.write(paragraph + '\n\n')
                                tokens_taken_from_file += num_tokens
                                total_tokens_written += num_tokens
                                pbar.update(num_tokens)

            print(f"-> Took {tokens_taken_from_file:,} tokens from {path.name}")

    print("\n\n--- ✅ Corpus Cleaning Complete! ---")
    print(f"Total tokens in final corpus: {total_tokens_written:,}")
    print(f"Paragraphs preserved: ✓")
    print(f"Clean data ready at: {cleaned_output_file}")

if __name__ == "__main__":
    create_clean_corpus_with_limits()