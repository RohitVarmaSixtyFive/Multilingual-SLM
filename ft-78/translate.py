"""Translate synthetic word replacement dataset from JSONL to Telugu."""
import requests
import json
import os
import time
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from threading import Lock

url = "https://ssmt.iiit.ac.in/onemt"

# Thread-safe progress tracking
progress_lock = Lock()
checkpoint_lock = Lock()

def run_mt_api_with_arguments(text, source, target, max_retries=3):
    """Run MT API with arguments and retry logic."""
    out = {"source_language": source, "target_language": target, "text": text, "mode": "versionvMD"}
    headers = {'Content-type': 'application/json', 'Accept': 'text/plain'}
    
    for attempt in range(max_retries):
        try:
            r = requests.post(url, data=json.dumps(out), headers=headers, timeout=30)
            json_output = r.json()
            target_text = json_output['data']
            return target_text
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Translation error after {max_retries} attempts: {e}")
                return text  # Return original text if all retries fail
            time.sleep(1)  # Wait before retry
    
    return text

def translate_single_text(text_data):
    """Translate a single text item - used for parallel processing."""
    text, source_lang, target_lang = text_data
    return run_mt_api_with_arguments(text, source_lang, target_lang)

def extract_sentence_and_words(input_text):
    """Extract the sentence and word replacement info from English input."""
    # Pattern: "In the sentence 'SENTENCE', change the word 'OLD_WORD' to 'NEW_WORD'."
    try:
        # Find the sentence between single quotes
        start_quote = input_text.find("'") + 1
        end_quote = input_text.find("'", start_quote)
        sentence = input_text[start_quote:end_quote]
        
        # Find the old word
        old_word_start = input_text.find("change the word '") + len("change the word '")
        old_word_end = input_text.find("'", old_word_start)
        old_word = input_text[old_word_start:old_word_end]
        
        # Find the new word
        new_word_start = input_text.find("' to '") + len("' to '")
        new_word_end = input_text.find("'", new_word_start)
        new_word = input_text[new_word_start:new_word_end]
        
        return sentence, old_word, new_word
    except Exception as e:
        print(f"Error parsing input: {input_text}")
        return None, None, None

def create_telugu_instruction(telugu_sentence, telugu_old_word, telugu_new_word):
    """Create Telugu instruction text."""
    return f"వాక్యంలో '{telugu_sentence}' లో '{telugu_old_word}' పదాన్ని '{telugu_new_word}' గా మార్చండి."

def translate_synthetic_record(record_data):
    """Translate a single synthetic word replacement record."""
    record, source_lang, target_lang = record_data
    
    # Extract components from English input
    sentence, old_word, new_word = extract_sentence_and_words(record["input"])
    
    if not all([sentence, old_word, new_word]):
        print(f"Failed to parse record: {record['input']}")
        return record  # Return original on parse failure
    
    try:
        # Prepare parallel translation tasks
        translation_tasks = [
            ("sentence", sentence),
            ("old_word", old_word), 
            ("new_word", new_word),
            ("output", record["output"])
        ]
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            # Submit all translation tasks
            future_to_type = {}
            for task_type, text in translation_tasks:
                future = executor.submit(translate_single_text, (text, source_lang, target_lang))
                future_to_type[future] = task_type
            
            # Collect results
            results = {}
            for future in as_completed(future_to_type):
                task_type = future_to_type[future]
                try:
                    result = future.result()
                    results[task_type] = result
                except Exception as e:
                    print(f"Error translating {task_type}: {e}")
                    # Use original text on error
                    original_map = {
                        "sentence": sentence,
                        "old_word": old_word,
                        "new_word": new_word,
                        "output": record["output"]
                    }
                    results[task_type] = original_map[task_type]
        
        # Create Telugu instruction
        telugu_instruction = create_telugu_instruction(
            results["sentence"], 
            results["old_word"], 
            results["new_word"]
        )
        
        # Create translated record
        translated_record = {
            "input": telugu_instruction,
            "output": results["output"],
            "original_input": record["input"],
            "original_output": record["output"]
        }
        
        return translated_record
        
    except Exception as e:
        print(f"Error translating record: {e}")
        return record

def save_checkpoint_jsonl(data, output_file, completed_count):
    """Save current progress to JSONL file (thread-safe)."""
    with checkpoint_lock:
        checkpoint_file = f"{output_file}.checkpoint"
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            for record in data:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

def load_checkpoint_jsonl(output_file):
    """Load previous progress if exists."""
    checkpoint_file = f"{output_file}.checkpoint"
    if os.path.exists(checkpoint_file):
        data = []
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return len(data), data
    return 0, []

def load_jsonl_dataset(input_file):
    """Load JSONL dataset from file."""
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def save_jsonl_dataset(data, output_file):
    """Save data to JSONL file."""
    with open(output_file, 'w', encoding='utf-8') as f:
        for record in data:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

def translate_dataset_parallel(input_file, output_file, source_lang, target_lang, max_workers=5, record_workers=3):
    """Translate the entire dataset using parallel processing."""
    print(f"Loading JSONL dataset from {input_file}...")
    
    # Load JSONL data instead of JSON
    data = load_jsonl_dataset(input_file)
    
    # Check for existing checkpoint
    start_index, translated_data = load_checkpoint_jsonl(output_file)
    
    if start_index > 0:
        print(f"Resuming translation from record {start_index + 1}...")
    else:
        print(f"Starting parallel translation of {len(data)} records from {source_lang} to {target_lang}...")
        print(f"Using {max_workers} parallel workers for records, {record_workers} workers per record")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    total_records = len(data)
    records_to_process = data[start_index:]
    
    # Prepare tasks for parallel execution
    tasks = [(record, source_lang, target_lang) for record in records_to_process]
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all translation tasks
        future_to_index = {executor.submit(translate_synthetic_record, task): start_index + i 
                          for i, task in enumerate(tasks)}
        
        # Process completed translations with progress bar
        with tqdm(total=len(tasks), desc="Translating Records", initial=0) as pbar:
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    translated_record = future.result()
                    translated_data.append(translated_record)
                    
                    # Save checkpoint every 10 records
                    if len(translated_data) % 10 == 0:
                        save_checkpoint_jsonl(translated_data, output_file, start_index + len(translated_data))
                        with progress_lock:
                            print(f"\nCheckpoint saved at record {start_index + len(translated_data)}/{total_records}")
                    
                    pbar.update(1)
                    
                except Exception as e:
                    print(f"\nError translating record {index + 1}: {e}")
                    # Save checkpoint on error
                    save_checkpoint_jsonl(translated_data, output_file, start_index + len(translated_data))
                    raise
    
    # Save final translated data in JSONL format
    print(f"\nSaving final translated dataset to {output_file}...")
    save_jsonl_dataset(translated_data, output_file)
    
    # Clean up checkpoint file
    checkpoint_file = f"{output_file}.checkpoint"
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    
    print(f"Translation complete! Saved {len(translated_data)} records in JSONL format.")

def translate_dataset_sequential(input_file, output_file, source_lang, target_lang):
    """Sequential translation method for JSONL files."""
    print(f"Loading JSONL dataset from {input_file}...")
    
    # Load JSONL data instead of JSON
    data = load_jsonl_dataset(input_file)
    
    # Check for existing checkpoint
    start_index, translated_data = load_checkpoint_jsonl(output_file)
    
    if start_index > 0:
        print(f"Resuming translation from record {start_index + 1}...")
    else:
        print(f"Starting sequential translation of {len(data)} records from {source_lang} to {target_lang}...")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    total_records = len(data)
    
    for i in tqdm(range(start_index, total_records), desc="Translating", initial=start_index, total=total_records):
        record = data[i]
        
        try:
            # Extract components from English input
            sentence, old_word, new_word = extract_sentence_and_words(record["input"])
            
            if not all([sentence, old_word, new_word]):
                print(f"Failed to parse record {i + 1}: {record['input']}")
                translated_data.append(record)  # Use original record
                continue
            
            # Translate components
            telugu_sentence = run_mt_api_with_arguments(sentence, source_lang, target_lang)
            time.sleep(0.1)
            
            telugu_old_word = run_mt_api_with_arguments(old_word, source_lang, target_lang)
            time.sleep(0.1)
            
            telugu_new_word = run_mt_api_with_arguments(new_word, source_lang, target_lang)
            time.sleep(0.1)
            
            telugu_output = run_mt_api_with_arguments(record["output"], source_lang, target_lang)
            time.sleep(0.1)
            
            # Create Telugu instruction
            telugu_instruction = create_telugu_instruction(telugu_sentence, telugu_old_word, telugu_new_word)
            
            # Create translated record
            translated_record = {
                "input": telugu_instruction,
                "output": telugu_output,
                "original_input": record["input"],
                "original_output": record["output"]
            }
            
            translated_data.append(translated_record)
            
            # Save checkpoint every 10 records
            if (i + 1) % 10 == 0:
                save_checkpoint_jsonl(translated_data, output_file, i + 1)
                print(f"Checkpoint saved at record {i + 1}/{total_records}")
            
            time.sleep(0.2)
            
        except Exception as e:
            print(f"Error translating record {i + 1}: {e}")
            save_checkpoint_jsonl(translated_data, output_file, i)
            raise
    
    # Save final translated data in JSONL format
    print(f"Saving final translated dataset to {output_file}...")
    save_jsonl_dataset(translated_data, output_file)
    
    # Clean up checkpoint file
    checkpoint_file = f"{output_file}.checkpoint"
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    
    print(f"Translation complete! Saved {len(translated_data)} records in JSONL format.")

def translate_all_datasets_parallel(max_workers=5):
    """Translate all JSONL datasets to Telugu using parallel processing."""
    datasets = [
        ("synthetic_word_replacement.jsonl", "synthetic_word_replacement_telugu.jsonl"),
        # Add more JSONL files here if needed
    ]
    
    for input_file, output_file in datasets:
        if os.path.exists(input_file):
            print(f"\n{'='*60}")
            print(f"Starting parallel translation: {input_file} -> {output_file}")
            print(f"{'='*60}")
            translate_dataset_parallel(input_file, output_file, "eng", "tel", max_workers=max_workers)
        else:
            print(f"Warning: {input_file} not found, skipping...")

def main():
    """Main function to handle command line arguments."""
    from sys import argv
    
    if len(argv) == 1:
        translate_all_datasets_parallel()
    elif len(argv) == 2:
        if argv[1] == "auto":
            translate_all_datasets_parallel()
        elif argv[1] == "sequential":
            # Force sequential mode
            datasets = [
                ("synthetic_word_replacement.jsonl", "synthetic_word_replacement_telugu.jsonl"),
            ]
            for input_file, output_file in datasets:
                if os.path.exists(input_file):
                    translate_dataset_sequential(input_file, output_file, "eng", "tel")
        elif argv[1].isdigit():
            # Parallel with specified number of workers
            max_workers = int(argv[1])
            translate_all_datasets_parallel(max_workers=max_workers)
        else:
            print("Invalid argument. Use 'auto', 'sequential', or a number for max workers.")
    elif len(argv) == 5:
        # Individual file translation (parallel by default)
        input_file, output_file, source_lang, target_lang = argv[1:5]
        translate_dataset_parallel(input_file, output_file, source_lang, target_lang)
    elif len(argv) == 6:
        # Individual file with worker count
        input_file, output_file, source_lang, target_lang, workers = argv[1:6]
        max_workers = int(workers)
        translate_dataset_parallel(input_file, output_file, source_lang, target_lang, max_workers=max_workers)
    else:
        print("Usage:")
        print("  python translate_jsonl.py                    # Auto parallel translation")
        print("  python translate_jsonl.py auto               # Auto parallel translation")
        print("  python translate_jsonl.py sequential         # Sequential translation")
        print("  python translate_jsonl.py 8                  # Parallel with 8 workers")
        print("  python translate_jsonl.py <input> <output> <src> <tgt>")
        print("  python translate_jsonl.py <input> <output> <src> <tgt> <workers>")

    # Show sample of translated data if exists
    output_file = "synthetic_word_replacement_telugu.jsonl"
    if os.path.exists(output_file):
        print("\nSample of translated data:")
        with open(output_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i < 3:  # Show first 3 examples
                    record = json.loads(line)
                    print(f"\nExample {i+1}:")
                    print(f"Input: {record['input']}")
                    print(f"Output: {record['output']}")

if __name__ == '__main__':
    main()