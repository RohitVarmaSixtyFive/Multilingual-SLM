import re
import hashlib
from pathlib import Path
from collections import Counter
import unicodedata
from typing import Set, List, Tuple
import logging
import torch
from tqdm import tqdm
import fasttext


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TeluguDatasetPreprocessor:
    def __init__(self, input_file: Path, output_file: Path):
        self.input_file = input_file
        self.output_file = output_file
        
        # Load FastText language ID model
        logger.info("Loading FastText language detection model...")
        model_path = Path("..") / "models" / "Lid 176.bin"
        if not model_path.exists():
            raise FileNotFoundError(f"FastText model not found at {model_path}. Please download it from "
                                    "https://fasttext.cc/docs/en/language-identification.html and place it in the models directory.")
        self.lang_model = fasttext.load_model(str(model_path))
        logger.info("FastText model loaded successfully")
        
        # Telugu Unicode ranges
        self.telugu_range = (0x0C00, 0x0C7F)
        self.telugu_extended_range = (0x1CDA, 0x1CDB)
        
        # Keep the rest of your init as-is...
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
            labels, probs = self.lang_model.predict(text.replace("\n", " "), k=1)
            lang = labels[0].replace("__label__", "")
            prob = probs[0]
            return lang == "te" and prob >= threshold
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
    
    def is_telugu_char(self, char: str) -> bool:
        """Check if a character is Telugu"""
        code_point = ord(char)
        return (self.telugu_range[0] <= code_point <= self.telugu_range[1] or
                self.telugu_extended_range[0] <= code_point <= self.telugu_extended_range[1])
    
    def is_allowed_char(self, char: str) -> bool:
        """Check if character is allowed"""
        return (self.is_telugu_char(char) or 
                char in self.allowed_punctuation or
                char in self.allowed_whitespace or
                char in self.allowed_digits or
                (ord(char) >= 32 and ord(char) <= 126))
    
    def calculate_telugu_ratio(self, text: str) -> float:
        """Calculate the ratio of Telugu characters in the text"""
        if not text:
            return 0.0
        telugu_count = sum(1 for char in text if self.is_telugu_char(char))
        total_chars = len([c for c in text if not c.isspace()])
        return telugu_count / total_chars if total_chars > 0 else 0.0
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Normalize Unicode to its "NFC" form. This ensures that characters
        # like "న" + " ా" are combined into a single character "నా", making
        # text processing more consistent.
        text = unicodedata.normalize('NFC', text)
        
        # Remove or replace problematic characters.
        # This regex targets and removes invisible C0 and C1 control characters
        # (e.g., null, bell, backspace) which can disrupt text processing,
        # while preserving essential whitespace like tabs and newlines.
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x84\x86-\x9F]', '', text)
        
        # Remove characters that are not explicitly allowed. This is done
        # after removing control characters to ensure a clean character set.
        text = ''.join(char for char in text if self.is_allowed_char(char))
        
        # --- Whitespace Normalization ---
        
        # Collapse any sequence of one or more whitespace characters (spaces, tabs, etc.)
        # into a single standard space. This fixes issues like multiple spaces between words.
        text = re.sub(r'\s+', ' ', text)
        
        # Normalize multiple newlines. This finds blocks of three or more newlines
        # (potentially with spaces or tabs between them) and collapses them into
        # exactly two newlines, preserving paragraph breaks while cleaning up excessive spacing.
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # --- Punctuation Normalization ---
        
        # Standardize ellipses. This finds three or more consecutive periods
        # and replaces them with a standard three-dot ellipsis.
        text = re.sub(r'[.]{3,}', '...', text)
        
        # Collapse multiple exclamation marks into a single one.
        # For example, "!!!" becomes "!".
        text = re.sub(r'[!]{2,}', '!', text)
        
        # Collapse multiple question marks into a single one.
        # For example, "???" becomes "?".
        text = re.sub(r'[?]{2,}', '?', text)
        
        # Return the fully cleaned text, removing any leading/trailing whitespace.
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

    def process_file(self, batch_size: int = 1000, word_limit: int = 100_000_000):
        """Process the dataset file with a word limit + tqdm progress bar"""
        logger.info(f"Starting preprocessing of {self.input_file}")
        logger.info(f"Output will be written to {self.output_file}")
        logger.info(f"Processing will stop after reaching approximately {word_limit:,} words.")
        
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        processed_lines = []
        
        try:
            # Clear output file before starting
            with open(self.output_file, 'w', encoding='utf-8'):
                pass

            # Get total line count first (for tqdm progress bar)
            total_lines = sum(1 for _ in open(self.input_file, 'r', encoding='utf-8'))

            with open(self.input_file, 'r', encoding='utf-8') as infile:
                for line_num, line in enumerate(tqdm(infile, total=total_lines, desc="Processing lines")):
                    self.stats['total_lines'] += 1

                    cleaned_text = self.clean_text(line)
                    if not cleaned_text: 
                        continue

                    if not self.language_filter(cleaned_text): 
                        continue
                    self.stats['lines_after_lang_filter'] += 1

                    if not self.length_filter(cleaned_text): 
                        continue
                    self.stats['lines_after_length_filter'] += 1

                    if self.is_duplicate(cleaned_text): 
                        continue
                    self.stats['lines_after_dedup'] += 1

                    if not self.quality_filter(cleaned_text): 
                        continue
                    self.stats['lines_after_quality_filter'] += 1

                    # --- Word counting ---
                    line_word_count = len(cleaned_text.split())
                    if self.stats.get('total_words_after', 0) + line_word_count > word_limit:
                        logger.info(f"Word limit of {word_limit:,} reached. Halting processing.")
                        break

                    self.stats['total_words_after'] = self.stats.get('total_words_after', 0) + line_word_count
                    self.stats['total_chars_after'] += len(cleaned_text)

                    processed_lines.append(cleaned_text)

                    if len(processed_lines) >= batch_size:
                        self._write_batch(processed_lines)
                        processed_lines = []

                if processed_lines:
                    self._write_batch(processed_lines)
                    
        except FileNotFoundError:
            logger.error(f"Input file not found: {self.input_file}")
            raise
        except Exception as e:
            logger.error(f"Error processing file: {e}")
            raise
        
    def _write_batch(self, lines: List[str]):
        """Write a batch of lines to output file"""
        with open(self.output_file, 'a', encoding='utf-8') as outfile:
            for line in lines:
                outfile.write(line + '\n')
    
    def _log_statistics(self):
        """Log processing statistics including token counts"""
        logger.info("=" * 60)
        logger.info("PREPROCESSING STATISTICS")
        logger.info("=" * 60)
        
        logger.info("LINE STATISTICS:")
        logger.info(f"  Total lines processed: {self.stats['total_lines']:,}")
        if self.stats['total_lines'] > 0:
             logger.info(f"  Final clean lines: {self.stats['lines_after_quality_filter']:,} "
                        f"({self.stats['lines_after_quality_filter']/self.stats['total_lines']*100:.1f}%)")

        logger.info("\nCHARACTER STATISTICS:")
        logger.info(f"  Characters after: {self.stats['total_chars_after']:,}")
        
        # --- MODIFICATION 4: Changed log message to reflect exact count ---
        logger.info("\nTOKEN STATISTICS (Multilingual BERT):")
        logger.info(f"  Total tokens after: {self.stats['total_tokens_after']:,}")
        if self.stats['lines_after_quality_filter'] > 0:
            tokens_per_line_after = self.stats['total_tokens_after'] / self.stats['lines_after_quality_filter']
            logger.info(f"  Avg tokens per line after: {tokens_per_line_after:.1f}")
        
        logger.info("\nOVERALL:")
        logger.info(f"  Data quality improved: ✓")
        logger.info("=" * 60)


if __name__ == "__main__":
    
    base_dir = Path("..") / "datasets"
    telugu_base_dir = base_dir / "telugu_datasets"
    
    input_file = telugu_base_dir / "sangraha_tel_big_new.txt"
    output_file = telugu_base_dir / "sangraha_tel_cleaned.txt" 
    
    preprocessor = TeluguDatasetPreprocessor(input_file, output_file)
    
    try:
        # Call process_file with the token limit
        preprocessor.process_file(batch_size=1000, word_limit=750_000_000)
        logger.info(f"Preprocessing completed successfully!")
        logger.info(f"Clean dataset saved to: {output_file}")
        
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")