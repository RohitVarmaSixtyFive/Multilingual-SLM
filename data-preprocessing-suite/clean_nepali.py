import re
import hashlib
from pathlib import Path
from collections import Counter
import unicodedata
from typing import Set, List, Tuple
import logging
import torch
from tqdm import tqdm


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


import fasttext

class NepaliDatasetPreprocessor:
    def __init__(self, input_file: Path, output_file: Path):
        self.input_file = input_file
        self.output_file = output_file
        
        # --- MODIFICATION 1: Set language code for Nepali ---
        self.lang_code = "ne"
        
        # Load FastText language ID model
        logger.info("Loading FastText language detection model...")
        model_path = Path("..") / "models" / "Lid 176.bin"
        if not model_path.exists():
            raise FileNotFoundError(f"FastText model not found at {model_path}. Please download it from "
                                    "https://fasttext.cc/docs/en/language-identification.html and place it in the models directory.")
        self.lang_model = fasttext.load_model(str(model_path))
        logger.info("FastText model loaded successfully")
        
        # --- MODIFICATION 2: Changed to Devanagari Unicode range for Nepali ---
        self.nepali_range = (0x0900, 0x097F) # Devanagari script range
        
        self.allowed_punctuation = set('.,!?;:()\'"[]{}/-_@#$%^&*+=<>~`|\\')
        self.allowed_whitespace = set(' \t\n\r')
        self.allowed_digits = set('0123456789')
        
        # Initialize statistics dictionary
        self.stats = {
            'total_lines': 0,
            'lines_after_lang_filter': 0,
            'lines_after_length_filter': 0,
            'lines_after_dedup': 0,
            'lines_after_quality_filter': 0,
            'total_tokens_after': 0,
            'total_chars_after': 0
        }
        self.seen_hashes = set()
        
        # Initialize tokenizer for token counting
        try:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')
            logger.info("BERT tokenizer loaded successfully")
        except ImportError:
            logger.warning("transformers library not available. Token counting will use simple word splitting.")
            self.tokenizer = None
        except Exception as e:
            logger.warning(f"Failed to load BERT tokenizer: {e}. Token counting will use simple word splitting.")
            self.tokenizer = None

    def language_filter(self, text: str, threshold: float = 0.9) -> bool:
        """Filter text using FastText language detection"""
        try:
            # Predict the language of the text. The model returns a label (e.g., '__label__ne') and a probability.
            labels, probs = self.lang_model.predict(text.replace("\n", " "), k=1)
            lang = labels[0].replace("__label__", "")
            prob = probs[0]
            # --- MODIFICATION 3: Check for the Nepali language code ---
            return lang == self.lang_code and prob >= threshold
        except Exception as e:
            logger.warning(f"FastText language detection failed: {e}")
            return False

    def count_tokens(self, text: str) -> int:
        """Count tokens using multilingual BERT tokenizer"""
        try:
            return len(self.tokenizer.encode(text, add_special_tokens=False, truncation=False))
        except Exception as e:
            logger.warning(f"Error tokenizing text: {e}")
            return 0
    
    def is_nepali_char(self, char: str) -> bool:
        """Check if a character is within the Devanagari script range"""
        code_point = ord(char)
        return self.nepali_range[0] <= code_point <= self.nepali_range[1]
    
    def is_allowed_char(self, char: str) -> bool:
        return (self.is_nepali_char(char) or 
                char in self.allowed_punctuation or
                char in self.allowed_whitespace or
                char in self.allowed_digits or
                (ord(char) >= 32 and ord(char) <= 126)) # Basic Latin characters
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text (language-agnostic parts)"""
        text = unicodedata.normalize('NFC', text)
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F]', '', text)
        text = ''.join(char for char in text if self.is_allowed_char(char))
        
        # Whitespace and punctuation normalization (remains the same)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        
        return text.strip()
    
    def length_filter(self, text: str, min_length: int = 10, max_length: int = 10000) -> bool:
        """Filter text based on length"""
        return min_length <= len(text.strip()) <= max_length
    
    def get_text_hash(self, text: str) -> str:
        """Get hash of normalized text for deduplication"""
        normalized = re.sub(r'\s+', ' ', text.strip().lower())
        return hashlib.md5(normalized.encode('utf-8')).hexdigest()
    
    def is_duplicate(self, text: str) -> bool:
        """Check if text is duplicate based on hash"""
        text_hash = self.get_text_hash(text)
        if text_hash in self.seen_hashes:
            return True
        self.seen_hashes.add(text_hash)
        return False
    
    def quality_filter(self, text: str) -> bool:
        """Additional quality filters"""
        if len(text.split()) < 3: return False
        if len(set(text.lower())) < 5: return False
        char_counts = Counter(text.lower())
        if text and max(char_counts.values()) / len(text) > 0.5: return False
        punct_count = sum(1 for char in text if char in self.allowed_punctuation)
        if text and punct_count / len(text) > 0.3: return False
        return True

    def process_file(self, batch_size: int = 1000, token_limit: int = 1_000_000_000):
        """Process the dataset file with a token limit + tqdm progress bar"""
        logger.info(f"Starting preprocessing of {self.input_file}")
        logger.info(f"Output will be written to {self.output_file}")
        logger.info(f"Processing will stop after reaching approximately {token_limit:,} tokens.")
        
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        processed_lines = []
        
        try:
            with open(self.output_file, 'w', encoding='utf-8'): pass # Clear output file
            total_lines = sum(1 for _ in open(self.input_file, 'r', encoding='utf-8'))

            with open(self.input_file, 'r', encoding='utf-8') as infile:
                for line in tqdm(infile, total=total_lines, desc="Processing lines"):
                    self.stats['total_lines'] += 1
                    cleaned_text = self.clean_text(line)
                    if not cleaned_text: continue
                    if not self.language_filter(cleaned_text): continue
                    self.stats['lines_after_lang_filter'] += 1
                    if not self.length_filter(cleaned_text): continue
                    self.stats['lines_after_length_filter'] += 1
                    if self.is_duplicate(cleaned_text): continue
                    self.stats['lines_after_dedup'] += 1
                    if not self.quality_filter(cleaned_text): continue
                    self.stats['lines_after_quality_filter'] += 1

                    line_token_count = self.count_tokens(cleaned_text)
                    if self.stats['total_tokens_after'] + line_token_count > token_limit:
                        logger.info(f"Token limit of {token_limit:,} reached. Halting processing.")
                        break

                    self.stats['total_tokens_after'] += line_token_count
                    self.stats['total_chars_after'] += len(cleaned_text)
                    processed_lines.append(cleaned_text)

                    if len(processed_lines) >= batch_size:
                        self._write_batch(processed_lines)
                        processed_lines = []

                if processed_lines: self._write_batch(processed_lines)
                    
        except FileNotFoundError:
            logger.error(f"Input file not found: {self.input_file}")
            raise
        except Exception as e:
            logger.error(f"Error processing file: {e}")
            raise
        
        self._log_statistics()
    
    def _write_batch(self, lines: List[str]):
        """Write a batch of lines to output file"""
        with open(self.output_file, 'a', encoding='utf-8') as outfile:
            for line in lines:
                outfile.write(line + '\n')
    
    def _log_statistics(self):
        """Log processing statistics"""
        logger.info("=" * 60)
        logger.info("PREPROCESSING STATISTICS")
        logger.info("=" * 60)
        logger.info(f"Total lines processed: {self.stats['total_lines']:,}")
        if self.stats['total_lines'] > 0:
             logger.info(f"Final clean lines: {self.stats['lines_after_quality_filter']:,} "
                        f"({self.stats['lines_after_quality_filter']/self.stats['total_lines']*100:.1f}%)")
        logger.info(f"Total tokens after: {self.stats['total_tokens_after']:,}")
        logger.info("=" * 60)

# --- MODIFICATION 6: Updated file paths and instantiation for Nepali ---
if __name__ == "__main__":
    base_dir = Path("..") / "datasets"
    nepali_base_dir = base_dir / "nepali_datasets"
    
    # Update these file paths to match your Nepali dataset
    input_file = nepali_base_dir / "nepali_corpus_500M.txt"
    output_file = nepali_base_dir / "nepali_preprocessed.txt"
    
    # Instantiate the new class
    preprocessor = NepaliDatasetPreprocessor(input_file, output_file)
    
    try:
        # Process with a 1 billion token limit
        preprocessor.process_file(batch_size=1000, token_limit=600_000_000)
        logger.info("Preprocessing completed successfully!")
        logger.info(f"Clean Nepali dataset saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")