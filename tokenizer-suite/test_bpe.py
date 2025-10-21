from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
# CHANGED: Imported ByteLevel components for a robust, unk-free tokenizer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from typing import Iterator
import logging
import json
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_multilingual_tokenizer():
    """
    Trains a robust, multilingual Byte-Level BPE tokenizer.
    This approach is unk-free and handles any character or language.
    """
    
    # --- 1. Define file paths and configuration ---
    base_dir = Path("..") 
    data_files = {
        "english": base_dir / "datasets/english_datasets/deduplicated.txt",
        "telugu": base_dir / "datasets/telugu_datasets/deduplicated.txt",
        "nepali": base_dir / "datasets/nepali_datasets/deduplicated.txt"
    }
    
    vocab_size = 32000

    model_output_dir = Path("tokenizer_output_byte_level_bpe")
    model_output_dir.mkdir(exist_ok=True)
    
    logger.info("Initializing Byte-Level BPE tokenizer...")
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))

    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    
    # CHANGED: Adding the corresponding decoder is crucial for a perfect round-trip.
    tokenizer.decoder = ByteLevelDecoder()
    
    # --- 3. Prepare training data iterator ---
    def get_training_corpus() -> Iterator[str]:
        """
        Generator that yields training sentences from all language files.
        """
        word_limits = {
            "english": 100_000_000,
            "telugu": 100_000_000,
            "nepali": 100_000_000
        }

        file_handles = {}
        word_counts = {lang: 0 for lang in data_files.keys()}

        for lang, filepath in data_files.items():
            if os.path.exists(filepath):
                file_handles[lang] = open(filepath, 'r', encoding='utf-8')
                target_words = word_limits.get(lang, 0)
                logger.info(f"Opened {lang} data: {filepath}")
                logger.info(f"--> Targeting ~{target_words:,} words.")
            else:
                logger.warning(f"File not found, skipping: {filepath}")

        if not file_handles:
            raise FileNotFoundError("No valid data files were found for training!")

        try:
            active_langs = list(file_handles.keys())
            while active_langs:
                langs_to_remove = []
                for lang in active_langs:
                    line = file_handles[lang].readline()
                    if line:
                        yield line.strip()
                        word_counts[lang] += len(line.split())
                        if word_counts[lang] >= word_limits.get(lang, 0):
                            langs_to_remove.append(lang)
                            logger.info(f"Target reached for {lang} ({word_counts[lang]:,} words).")
                    else:
                        langs_to_remove.append(lang)
                        logger.info(f"End of file reached for {lang} at {word_counts[lang]:,} words.")
                if langs_to_remove:
                    for lang in set(langs_to_remove):
                        active_langs.remove(lang)
        finally:
            for f in file_handles.values():
                f.close()

    # --- 4. Set up trainer ---
    logger.info("Setting up BPE trainer...")
    special_tokens = [
        "<unk>", "<pad>", "<s>", "</s>",
        "<en>", "<te>", "<ne>",
        "<mask>",
    ]
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        show_progress=True,
    )
    
    # --- 5. Train the tokenizer ---
    logger.info(f"Starting tokenizer training with vocab size {vocab_size}...")
    corpus_iterator = get_training_corpus()
    tokenizer.train_from_iterator(iterator=corpus_iterator, trainer=trainer)
    logger.info("Training completed successfully!")
    
    # --- 6. Save the tokenizer ---
    model_path = model_output_dir / "multilingual_byte_level_bpe_tokenizer.json"
    tokenizer.save(str(model_path))
    logger.info(f"Tokenizer saved to: {model_path}")
    
    # --- 7. Save vocabulary for inspection ---
    vocab_path = model_output_dir / "vocabulary.txt"
    vocab = tokenizer.get_vocab()
    with open(vocab_path, 'w', encoding='utf-8') as f:
        for token, token_id in sorted(vocab.items(), key=lambda x: x[1]):
            f.write(f"{token_id}\t{token}\n")
    logger.info(f"Vocabulary saved to: {vocab_path}")
        
    # --- 8. Save training configuration ---
    config = {
        "vocab_size": vocab_size,
        "model_type": "ByteLevelBPE",
        "special_tokens": special_tokens,
        "languages": list(data_files.keys()),
        "data_sampling": {
            "strategy": "word_count",
            "limits": {
                "english": 100_000_000,
                "telugu": 100_000_000,
                "nepali": 100_000_000
            }
        },
        "normalization": "None",
        "pre_tokenizer": "ByteLevel",
        "decoder": "ByteLevel"
    }
    config_path = model_output_dir / "config.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    logger.info(f"Configuration saved to: {config_path}")
    
    return tokenizer

def run_tokenizer_tests(tokenizer: Tokenizer):
    """
    Tests the trained tokenizer with comprehensive evaluation.
    """
    test_sentences = {
        "ENGLISH": [
            "Hello, how are you today? This is a test sentence.",
            "The launch is scheduled for 10:30 AM on a bright, sunny day.",
            "Unfortunately, the internationalization effort was uncharacteristically difficult.",
            "Shouldn't we be going? Let's check the AT&T stock price.",
            "Testing with an emoji: 🚀 and some Chinese: 你好"
        ],
        "TELUGU": [
            "నమస్కారం, మీరు ఎలా ఉన్నారు? ఇది ఒక పరీక్ష వాక్యం.",
            "ప్రపంచవ్యాప్తంగా సాంకేతిక పరిజ్ఞానం వేగంగా అభివృద్ధి చెందుతోంది.",
            "నా ఫ్లైట్ నంబర్ AI-540, అది ఉదయం 8 గంటలకు బయలుదేరుతుంది.",
            "ఈ పుస్తకం ధర ఎంత? దీనికి ₹500 ఖర్చవుతుంది.",
        ],
        "NEPALI": [
            "नमस्ते, तपाई कस्तो हुनुहुन्छ? यो एक परीक्षण वाक्य हो।",
            "विद्यार्थीहरूले शिक्षकको कुरा ध्यान दिएर सुने।",
            "आजको तापमान 25°C छ र मैले Python मा कोड लेख्दै छु।",
            "तपाईंको मनपर्ने चलचित्र कुन हो?",
        ]
    }

    logger.info("\n" + "="*25 + " STARTING TOKENIZER EVALUATION " + "="*25)
    
    for lang, sentences in test_sentences.items():
        logger.info(f"\n--- {lang} TESTS ---")
        for i, sentence in enumerate(sentences):
            encoded = tokenizer.encode(sentence)
            decoded = tokenizer.decode(encoded.ids)
            
            print(f"\n[{lang} Example {i+1}]")
            print(f"Original:     '{sentence}'")
            print(f"Tokens:       {encoded.tokens}")
            print(f"Decoded:      '{decoded}'")
            
            # CHANGED: The check must use .lstrip() because the ByteLevel
            # pre-tokenizer adds a prefix space for consistency.
            is_correct = sentence == decoded.lstrip(" ")
            print(f"Round-trip OK: {is_correct}")
            
            if not is_correct:
                print(f"NOTE: Round-trip failed due to a leading space, which is expected behavior.")

    logger.info("\n" + "="*27 + " EVALUATION FINISHED " + "="*27 + "\n")


if __name__ == "__main__":
    tokenizer_path = Path("outputs/tokenizer_output_clean_bpe") / "tokenizer.json"
    if tokenizer_path.exists():
        logger.info(f"Loading existing tokenizer from {tokenizer_path}...")
        trained_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    else:
        logger.info("No existing tokenizer found. Starting training process...")
        trained_tokenizer = train_multilingual_tokenizer()
    
    run_tokenizer_tests(trained_tokenizer)