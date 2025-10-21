from pathlib import Path
from tokenizers import Tokenizer, Encoding
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('tokenizer_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def visualize_tokens(original_text: str, encoding: Encoding) -> list[str]:
    """
    Creates a human-readable list of tokens using offset information.
    """
    display_tokens = []
    for token_str, (start, end) in zip(encoding.tokens, encoding.offsets):
        if start == end:
            display_tokens.append(token_str)
        else:
            display_tokens.append(original_text[start:end])
    return display_tokens

def comprehensive_tokenizer_evaluation(tokenizer: Tokenizer) -> None:
    """
    Comprehensive evaluation of the trained tokenizer across multiple dimensions.
    """
    test_cases = {
        "English": [
            "Hello world! How are you doing today?",
            "The quick brown fox jumps over the lazy dog.",
            "Advanced machine learning algorithms require substantial computational resources.",
            "COVID-19 pandemic changed our lives significantly in 2020-2023.",
            "Email me at john.doe@example.com or call +1-555-123-4567.",
        ],
        "Telugu": [
            "నమస్కారం! మీరు ఎలా ఉన్నారు?",
            "తెలుగు భాష చాలా అందమైనది మరియు శక్తివంతమైనది.",
            "కృత్రిమ మేధస్సు రంగంలో చాలా పురోగతి జరుగుతోంది.",
            "COVID-19 వల్ల ప్రపంచవ్యాప్తంగా చాలా మార్పులు వచ్చాయి.",
            "నా ఫోన్ నంబర్ +91-9876543210.",
        ],
        "Nepali": [
            "नमस्ते! तपाई कस्तो हुनुहुन्छ?",
            "नेपाली भाषा धेरै सुन्दर र समृद्ध छ।",
            "आर्टिफिसियल इन्टेलिजेन्स क्षेत्रमा धेरै प्रगति भैरहेको छ।",
            "COVID-19 ले विश्वभर ठूलो प्रभाव पारेको छ।",
            "मेरो इमेल ram.sharma@example.com हो।",
        ]
    }
    
    logger.info("\n" + "="*50)
    logger.info("COMPREHENSIVE TOKENIZER EVALUATION")
    logger.info("="*50)
    
    total_tests = 0
    perfect_roundtrips = 0
    total_compression_ratio = 0
    
    for language, sentences in test_cases.items():
        logger.info(f"\n--- {language.upper()} EVALUATION ---")
        
        for i, sentence in enumerate(sentences):
            total_tests += 1
            
            # Tokenize
            encoded = tokenizer.encode(sentence)
            decoded = tokenizer.decode(encoded.ids)
            
            # Calculate metrics
            compression_ratio = len(sentence) / len(encoded.tokens) if encoded.tokens else 0
            total_compression_ratio += compression_ratio
            
            is_perfect = sentence == decoded
            if is_perfect:
                perfect_roundtrips += 1
                
            readable_tokens = visualize_tokens(sentence, encoded)
            
            print(f"\n[{language} Test {i+1}]")
            print(f"Original:  '{sentence}'")
            print(f"Tokens:    {readable_tokens}")
            print(f"Count:     {len(encoded.tokens)} tokens")
            print(f"Decoded:   '{decoded}'")
            print(f"Perfect:   {is_perfect}")
            print(f"Compression: {compression_ratio:.2f} chars/token")
    
    # Summary statistics
    avg_compression = total_compression_ratio / total_tests if total_tests > 0 else 0
    success_rate = (perfect_roundtrips / total_tests) * 100 if total_tests > 0 else 0
    
    logger.info(f"\n--- EVALUATION SUMMARY ---")
    logger.info(f"Total tests: {total_tests}")
    logger.info(f"Perfect roundtrips: {perfect_roundtrips} ({success_rate:.1f}%)")
    logger.info(f"Average compression: {avg_compression:.2f} chars/token")
    
    # Test special tokens and edge cases
    logger.info(f"\n--- SPECIAL TOKENS & EDGE CASES ---")
    special_tests = [
        "<en> Hello <te> నమస్కారం <ne> नमस्ते </s>",
        "Mixed: Hello నమస్కారం नमस्ते 123!@#",
        "Numbers: 123456789, 3.14159, -42",
        "URLs: https://www.example.com/path?param=value",
        "Code: def hello(): return 'world'",
    ]
    
    for test in special_tests:
        encoded = tokenizer.encode(test)
        decoded = tokenizer.decode(encoded.ids)
        print(f"\nSpecial: '{test}'")
        print(f"Tokens:  {len(encoded.tokens)}")
        print(f"Perfect: {test == decoded}")

if __name__ == "__main__":
    
    output_dir = Path('..') / "tokenizer-suite" / "tokenizer_multilingual_bpe_v3"
    existing_tokenizer_path = output_dir / "tokenizer.json"
    print(existing_tokenizer_path)
    tokenizer = Tokenizer.from_file(str(existing_tokenizer_path))
    comprehensive_tokenizer_evaluation(tokenizer)