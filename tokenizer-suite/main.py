from pathlib import Path
from tokenizers import Tokenizer, Encoding
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.normalizers import NFKC
from tokenizers.processors import BertProcessing
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from typing import Iterator, Dict, List, TextIO
import logging
import json
import os
import time
import random

# (Your logging configuration remains the same)
logger = logging.getLogger(__name__)

def _word_chunk_generator(file_handle: TextIO, chunk_size_words: int) -> Iterator[List[str]]:
    """Helper generator to yield chunks of lines from a file."""
    buffer = []
    current_words = 0
    while True:
        line = file_handle.readline()
        if not line:  # End of file
            if buffer:
                yield buffer
            break
        
        stripped_line = line.strip()
        if stripped_line:
            buffer.append(stripped_line)
            current_words += len(stripped_line.split())
        
        if current_words >= chunk_size_words:
            yield buffer
            buffer = []
            current_words = 0

class MultilingualByteLevelBPETrainer:
    
    def __init__(self, config: Dict):
        self.config = config
        self.vocab_size = config.get('vocab_size', 32000)
        self.base_dir = Path(config.get('base_dir', '..'))
        self.output_dir = Path(config.get('output_dir', 'tokenizer_output_byte_level_bpe'))
        self.output_dir.mkdir(exist_ok=True)
        
        # Language-specific configurations
        self.data_files = config.get('data_files', {})
        self.sampling_weights = config.get('sampling_weights', {})
        self.word_limits = config.get('word_limits', {})
        
        # Training parameters
        self.min_frequency = config.get('min_frequency', 2)
        self.max_token_length = config.get('max_token_length', 16)
        self.dropout = config.get('dropout', None)
        self.chunk_size_words = config.get('chunk_size_words', 1000)

    # ... create_tokenizer and get_special_tokens methods are unchanged ...
    def create_tokenizer(self) -> Tokenizer:
        logger.info("Initializing Byte-Level BPE tokenizer with advanced settings...")
        tokenizer = Tokenizer(BPE(unk_token="<unk>", dropout=self.dropout))
        tokenizer.normalizer = NFKC()
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
        tokenizer.decoder = ByteLevelDecoder()
        return tokenizer
    
    def get_special_tokens(self) -> List[str]:
        base_tokens = ["<unk>", "<pad>", "<s>", "</s>", "<mask>"]
        lang_tokens = [f"<{lang}>" for lang in self.data_files.keys()]
        task_tokens = ["<translate>", "<summarize>", "<generate>", "<code>", "<math>", "<qa>"]
        quality_tokens = ["<high_quality>", "<medium_quality>", "<low_quality>", "<formal>", "<informal>", "<technical>"]
        return base_tokens + lang_tokens + task_tokens + quality_tokens

    def create_balanced_data_iterator(self) -> Iterator[str]:
        """
        Creates a data iterator that samples from languages based on word counts,
        not line counts, to better respect sampling weights.
        """
        temperature = self.config.get('sampling_temperature', 0.5)
        total_weight = sum(self.sampling_weights.values())
        sampling_probs = {lang: (weight / total_weight) ** (1/temperature) for lang, weight in self.sampling_weights.items()}
        prob_sum = sum(sampling_probs.values())
        sampling_probs = {lang: prob / prob_sum for lang, prob in sampling_probs.items()}
        
        logger.info("Language sampling probabilities (word-based):")
        for lang, prob in sampling_probs.items():
            logger.info(f"  {lang}: {prob:.3f}")

        file_handles = {}
        for lang, filepath in self.data_files.items():
            if os.path.exists(filepath):
                file_handles[lang] = open(filepath, 'r', encoding='utf-8')
                logger.info(f"Opened {lang} data: {filepath}")
            else:
                logger.warning(f"File not found: {filepath}")
        
        if not file_handles:
            raise FileNotFoundError("No valid data files found!")

        # Create chunk generators for each language
        chunk_generators = {lang: _word_chunk_generator(fh, self.chunk_size_words) for lang, fh in file_handles.items()}
        
        word_counts = {lang: 0 for lang in self.data_files.keys()}
        total_words_processed = 0
        random.seed(42)
        active_langs = list(file_handles.keys())

        try:
            while active_langs:
                # Re-normalize probabilities for the currently active languages
                active_weights = [sampling_probs[lang] for lang in active_langs]
                sum_weights = sum(active_weights)
                normalized_weights = [w / sum_weights for w in active_weights]
                
                # Sample a language
                lang = random.choices(active_langs, weights=normalized_weights)[0]
                
                try:
                    # Get the next chunk of ~N words from the chosen language
                    chunk = next(chunk_generators[lang])
                    
                    for line in chunk:
                        word_count = len(line.split())
                        if word_counts[lang] + word_count >= self.word_limits.get(lang, float('inf')):
                            # If adding this line exceeds the limit, stop processing this language
                            logger.info(f"Word limit reached for {lang} at {word_counts[lang]:,} words. Discarding rest of chunk.")
                            active_langs.remove(lang)
                            break # Stop processing lines from this chunk

                        # Yield the line for training
                        yield f"<{lang}> {line}"
                        word_counts[lang] += word_count
                        total_words_processed += word_count

                        if total_words_processed % 500_000 < self.chunk_size_words:
                            logger.info(f"Processed ~{total_words_processed:,} words...")
                            for l in word_counts:
                                logger.info(f"  {l}: {word_counts[l]:,} words")

                except StopIteration:
                    # Generator is exhausted (EOF)
                    logger.info(f"End of file for {lang} at {word_counts[lang]:,} words.")
                    active_langs.remove(lang)

        finally:
            for f in file_handles.values():
                f.close()
            logger.info("Final word counts:")
            for lang, count in word_counts.items():
                logger.info(f"  {lang}: {count:,} words")

    # ... train_tokenizer method is unchanged ...
    def train_tokenizer(self) -> Tokenizer:
        tokenizer = self.create_tokenizer()
        special_tokens = self.get_special_tokens()
        logger.info(f"Training tokenizer with {len(special_tokens)} special tokens...")

        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=special_tokens,
            show_progress=True,
            min_frequency=self.min_frequency,
            max_token_length=self.max_token_length,
            continuing_subword_prefix="",
            end_of_word_suffix="",
        )
        
        logger.info(f"Starting training with vocab size {self.vocab_size}...")
        start_time = time.time()
        corpus_iterator = self.create_balanced_data_iterator()
        tokenizer.train_from_iterator(iterator=corpus_iterator, trainer=trainer)
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds!")
        
        tokenizer.post_processor = BertProcessing(
            ("<s>", tokenizer.token_to_id("<s>")),
            ("</s>", tokenizer.token_to_id("</s>"))
        )
        return tokenizer

    def save_tokenizer(self, tokenizer: Tokenizer) -> None:
        model_path = self.output_dir / "multilingual_byte_level_bpe.json"
        tokenizer.save(str(model_path))
        logger.info(f"Tokenizer saved to: {model_path}")
        
        vocab_path = self.output_dir / "vocabulary.txt"
        vocab = tokenizer.get_vocab()
        with open(vocab_path, 'w', encoding='utf-8') as f:
            for token, token_id in sorted(vocab.items(), key=lambda x: x[1]):
                f.write(f"{token_id}\t{repr(token)}\n")
        logger.info(f"Vocabulary saved to: {vocab_path}")
        
        # **FIXED**: Convert Path objects to strings for JSON serialization
        def make_serializable(obj):
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            return obj

        serializable_config = make_serializable(self.config)
        config_data = {
            **serializable_config,
            "training_info": {
                "vocab_size": len(vocab),
                "special_tokens_count": len(self.get_special_tokens()),
                "model_type": "ByteLevelBPE",
                "training_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        }
        
        config_path = self.output_dir / "config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Configuration saved to: {config_path}")
        
        hf_dir = self.output_dir / "huggingface_format"
        hf_dir.mkdir(exist_ok=True)
        tokenizer.save(str(hf_dir / "tokenizer.json"))
        
        hf_config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            # **FIXED**: Use string path for auto_map
            "auto_map": {"AutoTokenizer": ["tokenizer.json", None]},
            "model_max_length": 512, "pad_token": "<pad>", "unk_token": "<unk>",
            "bos_token": "<s>", "eos_token": "</s>", "clean_up_tokenization_spaces": False,
        }
        
        with open(hf_dir / "tokenizer_config.json", 'w') as f:
            json.dump(hf_config, f, indent=2)
        logger.info(f"HuggingFace format saved to: {hf_dir}")

def visualize_tokens(original_text: str, encoding: Encoding) -> list[str]:
    """Creates a human-readable list of tokens using offset information."""
    display_tokens = []
    for token_str, (start, end) in zip(encoding.tokens, encoding.offsets):
        if start == end: # Special tokens have (0, 0) offset
            display_tokens.append(token_str)
        else:
            display_tokens.append(original_text[start:end])
    return display_tokens

def comprehensive_tokenizer_evaluation(tokenizer: Tokenizer) -> None:
    """
    Comprehensive evaluation with corrected logic for round-trip checks
    and human-readable token display.
    """
    test_cases = {
        "English": ["Hello world! How are you doing today?", "The quick brown fox jumps over the lazy dog."],
        "Telugu": ["నమస్కారం! మీరు ఎలా ఉన్నారు?", "తెలుగు భాష చాలా అందమైనది మరియు శక్తివంతమైనది."],
        "Nepali": ["नमस्ते! तपाई कस्तो हुनुहुन्छ?", "नेपाली भाषा धेरै सुन्दर र समृद्ध छ।"]
    }
    
    logger.info("\n" + "="*50)
    logger.info("COMPREHENSIVE TOKENIZER EVALUATION")
    logger.info("="*50)
    
    for language, sentences in test_cases.items():
        logger.info(f"\n--- {language.upper()} EVALUATION ---")
        for i, sentence in enumerate(sentences):
            encoded = tokenizer.encode(sentence)
            # **FIXED**: Decode with skip_special_tokens=True for comparison
            decoded = tokenizer.decode(encoded.ids, skip_special_tokens=True)
            
            # **FIXED**: Compare original with the left-stripped decoded string
            is_perfect = sentence == decoded.lstrip() 
            readable_tokens = visualize_tokens(sentence, encoded)

            print(f"\n[{language} Test {i+1}]")
            print(f"Original:  '{sentence}'")
            print(f"Tokens:    {readable_tokens}")
            print(f"Count:     {len(encoded.tokens)} tokens")
            print(f"Decoded:   '{decoded}'")
            print(f"Perfect:   {is_perfect}")

def main():

    config = {
        'vocab_size': 50000, 
        'base_dir': '..',
        'output_dir': 'tokenizer_output_byte_level_bpe_50k',
        
        # Data files 
        'data_files': {
            'en': Path('..') / 'datasets/english_datasets/deduplicated.txt',
            'te': Path('..') / 'datasets/telugu_datasets/sangraha_tel_preprocessed_1.2B.txt',
            'ne': Path('..') / 'datasets/nepali_datasets/deduplicated.txt',
        },
        
        # Balanced sampling with slight preference for lower-resource languages
        'sampling_weights': {
            'en': 0.4,    # 40% English
            'te': 0.35,   # 35% Telugu  
            'ne': 0.25,   # 25% Nepali
        },
        
        # Word limits for balanced training
        'word_limits': {
            'en': 100_000_000,   # 80M words English
            'te': 100_000_000,   # 80M words Telugu
            'ne': 100_000_000,   # 40M words Nepali (if less data available)
        },
        
        # Training hyperparameters
        'min_frequency': 2,           # Remove very rare tokens
        'max_token_length': 16,       # Reasonable max token length
        'sampling_temperature': 0.7,  # Moderate temperature for balanced sampling
        'dropout': None,              # No dropout during training (can add for regularization)
    }
    
    # Initialize trainer
    trainer = MultilingualByteLevelBPETrainer(config)
    
    # Check if tokenizer already exists
    existing_tokenizer_path = trainer.output_dir / "tokenizer.json"
    
    if existing_tokenizer_path.exists():
        logger.info(f"Loading existing tokenizer from {existing_tokenizer_path}")
        tokenizer = Tokenizer.from_file(str(existing_tokenizer_path))
    else:
        logger.info("Training new tokenizer...")
        tokenizer = trainer.train_tokenizer()
        trainer.save_tokenizer(tokenizer)
    
    # Comprehensive evaluation
    comprehensive_tokenizer_evaluation(tokenizer)
    
    logger.info("\nTokenizer training and evaluation completed successfully!")

if __name__ == "__main__":
    main()
    