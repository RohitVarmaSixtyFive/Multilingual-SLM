# -*- coding: utf-8 -*-
"""
A robust script to train a multilingual BPE tokenizer for English, Telugu, and Nepali.
This script focuses on creating a clean, character-aware tokenizer with a good compression ratio.
"""
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterator, List

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFD, Sequence
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer

# --- 1. Configuration ---
CONFIG = {
    "base_dir": Path(".."),
    "output_dir": Path("tokenizer_multilingual_bpe_v3"),
    "vocab_size": 48000,  
    "min_frequency": 2,
    "data_files": {
        "en": "datasets/english_datasets/deduplicated.txt",
        "te": "datasets/telugu_datasets/deduplicated.txt",
        "ne": "datasets/nepali_datasets/deduplicated.txt",
    },
    # Proportional sampling weights for creating a balanced corpus
    "sampling_weights": {
        "en": 0.34,
        "te": 0.33,
        "ne": 0.33,
    },
    # Set word limits to control the size of the training corpus from each language
    "word_limits": {
        "en": 100_000_000,
        "te": 100_000_000,
        "ne": 100_000_000,
    },
}

# --- 2. Setup Logging ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class MultilingualTokenizerTrainer:
    """Encapsulates the logic for training and evaluating a multilingual tokenizer."""

    def __init__(self, config: Dict):
        self.config = config
        self.output_dir = Path(config["output_dir"])
        self.output_dir.mkdir(exist_ok=True)
        self.tokenizer = self._create_tokenizer()

    def _create_tokenizer(self) -> Tokenizer:
        """Initializes a new BPE tokenizer with recommended settings."""
        logger.info("Initializing BPE tokenizer with Metaspace pre-tokenizer...")
        tokenizer = Tokenizer(BPE(unk_token="<unk>"))
        # NFD normalization is excellent for decomposing complex Indic characters
        tokenizer.normalizer = Sequence([NFD()])
        tokenizer.pre_tokenizer = Metaspace(replacement=" ")
        return tokenizer

    def _get_special_tokens(self) -> List[str]:
        """Returns a list of special tokens to be added to the vocabulary."""
        return [
            "<unk>", "<s>", "</s>", "<pad>", "<mask>",
            "<en>", "<te>", "<ne>",  # Language codes
        ]

    def _create_balanced_iterator(self) -> Iterator[str]:
        """
        Creates a data iterator that samples from languages based on weights.
        This ensures a well-mixed corpus for training.
        """
        data_files = {
            lang: self.config["base_dir"] / path
            for lang, path in self.config["data_files"].items()
        }
        word_limits = self.config["word_limits"]
        weights = self.config["sampling_weights"]
        
        file_handles = {}
        for lang, filepath in data_files.items():
            if filepath.exists():
                file_handles[lang] = open(filepath, "r", encoding="utf-8")
                logger.info(f"Opened {lang} data: {filepath}")
            else:
                logger.warning(f"File not found, skipping: {filepath}")
        
        if not file_handles:
            raise FileNotFoundError("No valid data files were found!")
            
        active_langs = list(file_handles.keys())
        word_counts = {lang: 0 for lang in active_langs}
        total_words = 0
        
        try:
            while active_langs:
                # Choose a language based on the sampling weights
                lang = random.choices(active_langs, [weights[l] for l in active_langs])[0]
                line = file_handles[lang].readline()

                if line:
                    stripped_line = line.strip()
                    if stripped_line:
                        yield stripped_line
                        line_word_count = len(stripped_line.split())
                        word_counts[lang] += line_word_count
                        total_words += line_word_count
                        
                        if total_words % 1_000_000 == 0:
                            logger.info(f"Processed ~{total_words:,} words...")

                    if word_counts[lang] >= word_limits[lang]:
                        logger.info(f"Word limit reached for {lang} at {word_counts[lang]:,} words.")
                        active_langs.remove(lang)
                else:
                    logger.info(f"End of file for {lang} at {word_counts[lang]:,} words.")
                    active_langs.remove(lang)
        finally:
            for f in file_handles.values():
                f.close()
            logger.info("--- Final Word Counts ---")
            for lang, count in word_counts.items():
                logger.info(f"  {lang}: {count:,} words")

    def train(self):
        """Trains the tokenizer on the corpus."""
        special_tokens = self._get_special_tokens()
        trainer = BpeTrainer(
            vocab_size=self.config["vocab_size"],
            special_tokens=special_tokens,
            show_progress=True,
            min_frequency=self.config["min_frequency"],
            continuing_subword_prefix="##",
        )

        logger.info(f"Starting training with vocab size {self.config['vocab_size']}...")
        start_time = time.time()
        corpus_iterator = self._create_balanced_iterator()
        self.tokenizer.train_from_iterator(iterator=corpus_iterator, trainer=trainer)
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds!")

        # Set up post-processor for models like BERT/RoBERTa
        self.tokenizer.post_processor = TemplateProcessing(
            single="<s> $A </s>",
            special_tokens=[("<s>", self.tokenizer.token_to_id("<s>")),
                            ("</s>", self.tokenizer.token_to_id("</s>"))],
        )

    def save(self):
        """Saves the tokenizer and associated files."""
        model_path = self.output_dir / "tokenizer.json"
        self.tokenizer.save(str(model_path))
        logger.info(f"Tokenizer saved to: {model_path}")
        
        # Save vocabulary for easy inspection
        vocab_path = self.output_dir / "vocabulary.txt"
        vocab = self.tokenizer.get_vocab()
        with open(vocab_path, "w", encoding="utf-8") as f:
            for token, token_id in sorted(vocab.items(), key=lambda x: x[1]):
                f.write(f"{token_id}\t{token}\n")
        logger.info(f"Vocabulary saved to: {vocab_path}")
        
        # Save config for reproducibility
        config_path = self.output_dir / "training_config.json"
        serializable_config = {k: str(v) if isinstance(v, Path) else v for k, v in self.config.items()}
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(serializable_config, f, indent=2, ensure_ascii=False)
        logger.info(f"Configuration saved to: {config_path}")

        # Save in Hugging Face format for easy use with `transformers`
        hf_config_path = self.output_dir / "tokenizer_config.json"
        hf_config = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "model_max_length": 512,
        }
        with open(hf_config_path, "w", encoding="utf-8") as f:
            json.dump(hf_config, f, indent=2)
        logger.info("Hugging Face config saved.")

    def load(self, path: Path):
        """Loads a tokenizer from a file."""
        self.tokenizer = Tokenizer.from_file(str(path))
        logger.info(f"Successfully loaded tokenizer from {path}")

def run_evaluation(tokenizer: Tokenizer):
    """
    Performs a comprehensive evaluation of the tokenizer's performance.
    """
    test_sentences = {
        "ENGLISH": [
            "Hello, how are you today? This is a test sentence.",
            "Unfortunately, the internationalization effort was uncharacteristically difficult.",
        ],
        "TELUGU": [
            "నమస్కారం, మీరు ఎలా ఉన్నారు? ఇది ఒక పరీక్ష వాక్యం.",
            "ప్రపంచవ్యాప్తంగా సాంకేతిక పరిజ్ఞానం వేగంగా అభివృద్ధి చెందుతోంది.",
        ],
        "NEPALI": [
            "नमस्ते, तपाई कस्तो हुनुहुन्छ? यो एक परीक्षण वाक्य हो।",
            "विद्यार्थीहरूले शिक्षकको कुरा ध्यान दिएर सुने।",
        ]
    }

    logger.info("\n" + "=" * 25 + " TOKENIZER EVALUATION " + "=" * 25)
    for lang, sentences in test_sentences.items():
        print("\n" + "-" * 10 + f" {lang} " + "-" * 10)
        for i, sentence in enumerate(sentences):
            encoded = tokenizer.encode(sentence)
            decoded = tokenizer.decode(encoded.ids)
            
            compression = len(sentence) / len(encoded.tokens) if encoded.tokens else 0
            
            print(f"\n[{lang} Example {i+1}]")
            print(f"  Original:    '{sentence}'")
            print(f"  Tokens:      {encoded.tokens}")
            print(f"  # Tokens:    {len(encoded.tokens)}")
            print(f"  Decoded:     '{decoded}'")
            print(f"  Round-trip OK: {sentence == decoded}")
            print(f"  Compression:   {compression:.2f} chars/token")

    logger.info("\n" + "=" * 27 + " EVALUATION FINISHED " + "=" * 27 + "\n")


if __name__ == "__main__":
    trainer = MultilingualTokenizerTrainer(CONFIG)
    tokenizer_path = trainer.output_dir / "tokenizer.json"

    if tokenizer_path.exists():
        logger.info(f"Found existing tokenizer. Loading from {tokenizer_path}")
        trainer.load(tokenizer_path)
    else:
        logger.info("No existing tokenizer found. Starting new training process.")
        trainer.train()
        trainer.save()
    
    # Always run evaluation
    run_evaluation(trainer.tokenizer)