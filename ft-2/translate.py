"""Translate mCSQA dataset from JSON file with parallel processing."""
# Language codes for passing onto the API, 3 lettered language identifier.
# Kannada - kan, Punjabi - pun, Urdu - urd, Telugu - tel, Hindi - hin, Oriya - oryy,
# Bengali - ben, Tamil - tam, Malayalam - mal, Assamese - asm, Gujarati - guj,
# Marathi - mar, Nepali - nep, Maithili - mai, English - eng
import requests
import json
import os
from sys import argv
import time
from tqdm import tqdm
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue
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

def translate_choices_parallel(choices_data, source_lang, target_lang, max_workers=3):
    """Translate choices data using parallel requests."""
    translated_choices = {
        "label": choices_data["label"],  # Keep labels unchanged
        "text": []
    }
    
    # Prepare tasks for parallel execution
    tasks = [(text, source_lang, target_lang) for text in choices_data["text"]]
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all translation tasks
        future_to_index = {executor.submit(translate_single_text, task): i for i, task in enumerate(tasks)}
        
        # Collect results in order
        results = [None] * len(tasks)
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                result = future.result()
                results[index] = result
            except Exception as e:
                print(f"Error translating choice {index}: {e}")
                results[index] = tasks[index][0]  # Use original text on error
    
    translated_choices["text"] = results
    return translated_choices

def translate_record_parallel(record_data):
    """Translate a single record using parallel requests for different components."""
    record, source_lang, target_lang, max_workers = record_data
    
    # Prepare parallel tasks for question, choices, and correct answer
    tasks = [
        ("question", record["question"]),
        ("correct_answer", record["correct_answer_text"])
    ]
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit question and correct answer translation
        future_to_type = {}
        for task_type, text in tasks:
            future = executor.submit(translate_single_text, (text, source_lang, target_lang))
            future_to_type[future] = task_type
        
        # Translate choices in parallel (separate from main tasks)
        translated_choices = translate_choices_parallel(record["choices_data"], source_lang, target_lang, max_workers=2)
        
        # Collect results
        results = {}
        for future in as_completed(future_to_type):
            task_type = future_to_type[future]
            try:
                result = future.result()
                results[task_type] = result
            except Exception as e:
                print(f"Error translating {task_type}: {e}")
                if task_type == "question":
                    results[task_type] = record["question"]
                else:
                    results[task_type] = record["correct_answer_text"]
    
    # Create translated record
    translated_record = {
        "question": results["question"],
        "choices_data": translated_choices,
        "answer_key": record["answer_key"],  # Keep answer key unchanged
        "correct_answer_text": results["correct_answer"],
        "original_question": record["question"],  # Keep original for reference
        "original_correct_answer_text": record["correct_answer_text"]
    }
    
    return translated_record

def save_checkpoint(data, output_file, completed_count):
    """Save current progress to file (thread-safe)."""
    with checkpoint_lock:
        checkpoint_file = f"{output_file}.checkpoint"
        checkpoint_data = {
            "completed_count": completed_count,
            "data": data
        }
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)

def load_checkpoint(output_file):
    """Load previous progress if exists."""
    checkpoint_file = f"{output_file}.checkpoint"
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            checkpoint_data = json.load(f)
        return checkpoint_data["completed_count"], checkpoint_data["data"]
    return 0, []

def translate_dataset_parallel(input_file, output_file, source_lang, target_lang, max_workers=5, record_workers=3):
    """Translate the entire dataset using parallel processing."""
    print(f"Loading dataset from {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Check for existing checkpoint
    start_index, translated_data = load_checkpoint(output_file)
    
    if start_index > 0:
        print(f"Resuming translation from record {start_index + 1}...")
    else:
        print(f"Starting parallel translation of {len(data)} records from {source_lang} to {target_lang}...")
        print(f"Using {max_workers} parallel workers for records, {record_workers} workers per record")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    total_records = len(data)
    records_to_process = data[start_index:]
    
    # Prepare tasks for parallel execution
    tasks = [(record, source_lang, target_lang, record_workers) for record in records_to_process]
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all translation tasks
        future_to_index = {executor.submit(translate_record_parallel, task): start_index + i 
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
                        save_checkpoint(translated_data, output_file, start_index + len(translated_data))
                        with progress_lock:
                            print(f"\nCheckpoint saved at record {start_index + len(translated_data)}/{total_records}")
                    
                    pbar.update(1)
                    
                except Exception as e:
                    print(f"\nError translating record {index + 1}: {e}")
                    # Save checkpoint on error
                    save_checkpoint(translated_data, output_file, start_index + len(translated_data))
                    raise
    
    # Save final translated data
    print(f"\nSaving final translated dataset to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(translated_data, f, indent=2, ensure_ascii=False)
    
    # Clean up checkpoint file
    checkpoint_file = f"{output_file}.checkpoint"
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    
    print(f"Translation complete! Saved {len(translated_data)} records.")

def translate_dataset_sequential(input_file, output_file, source_lang, target_lang):
    """Original sequential translation method."""
    print(f"Loading dataset from {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Check for existing checkpoint
    start_index, translated_data = load_checkpoint(output_file)
    
    if start_index > 0:
        print(f"Resuming translation from record {start_index + 1}...")
    else:
        print(f"Starting sequential translation of {len(data)} records from {source_lang} to {target_lang}...")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    total_records = len(data)
    
    for i in tqdm(range(start_index, total_records), desc="Translating", initial=start_index, total=total_records):
        record = data[i]
        
        try:
            # Translate question
            translated_question = run_mt_api_with_arguments(
                record["question"], source_lang, target_lang
            )
            
            # Translate choices
            translated_choices = {
                "label": record["choices_data"]["label"],
                "text": []
            }
            for text in record["choices_data"]["text"]:
                translated_text = run_mt_api_with_arguments(text, source_lang, target_lang)
                translated_choices["text"].append(translated_text)
                time.sleep(0.1)
            
            # Translate correct answer text
            translated_correct_answer = run_mt_api_with_arguments(
                record["correct_answer_text"], source_lang, target_lang
            )
            
            # Create translated record
            translated_record = {
                "question": translated_question,
                "choices_data": translated_choices,
                "answer_key": record["answer_key"],
                "correct_answer_text": translated_correct_answer,
                "original_question": record["question"],
                "original_correct_answer_text": record["correct_answer_text"]
            }
            
            translated_data.append(translated_record)
            
            # Save checkpoint every 10 records
            if (i + 1) % 10 == 0:
                save_checkpoint(translated_data, output_file, i + 1)
                print(f"Checkpoint saved at record {i + 1}/{total_records}")
            
            time.sleep(0.2)
            
        except Exception as e:
            print(f"Error translating record {i + 1}: {e}")
            save_checkpoint(translated_data, output_file, i)
            raise
    
    # Save final translated data
    print(f"Saving final translated dataset to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(translated_data, f, indent=2, ensure_ascii=False)
    
    # Clean up checkpoint file
    checkpoint_file = f"{output_file}.checkpoint"
    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    
    print(f"Translation complete! Saved {len(translated_data)} records.")

def translate_all_datasets_parallel(max_workers=5):
    """Translate all English datasets to Telugu using parallel processing."""
    datasets = [
        ("data/english/mcsqa_train.json", "data/telugu/mcsqa_train_telugu.json"),
        ("data/english/mcsqa_validation.json", "data/telugu/mcsqa_validation_telugu.json"),
        ("data/english/mcsqa_test.json", "data/telugu/mcsqa_test_telugu.json")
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
    if len(argv) == 1:
        translate_all_datasets_parallel()
    elif len(argv) == 2:
        if argv[1] == "auto":
            translate_all_datasets_parallel()
        elif argv[1] == "sequential":
            # Force sequential mode
            datasets = [
                ("data/english/mcsqa_train.json", "data/telugu/mcsqa_train_telugu.json"),
                ("data/english/mcsqa_validation.json", "data/telugu/mcsqa_validation_telugu.json"),
                ("data/english/mcsqa_test.json", "data/telugu/mcsqa_test_telugu.json")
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
        print("  python translate.py                    # Auto parallel translation")
        print("  python translate.py auto               # Auto parallel translation")
        print("  python translate.py sequential         # Sequential translation")
        print("  python translate.py 8                  # Parallel with 8 workers")
        print("  python translate.py <input> <output> <src> <tgt>")
        print("  python translate.py <input> <output> <src> <tgt> <workers>")

if __name__ == '__main__':
    main()