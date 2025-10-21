#!/usr/bin/env python3
import json
from datasets import load_dataset

def download_and_save_dataset():
    """Download mCSQA dataset and save specified fields to JSON"""
    print("Loading mCSQA dataset...")
    raw = load_dataset("yusuke1997/mCSQA", "en")
    
    # Process each split
    for split_name, split_dataset in raw.items():
        print(f"Processing {split_name} split...")
        
        extracted_data = []
        
        for i in range(len(split_dataset)):
            question = split_dataset["question"][i]
            choices_data = split_dataset["choices"][i]
            answer_key = split_dataset["answerKey"][i]
            
            # Find correct answer text
            correct_answer_text = ""
            for label, text in zip(choices_data["label"], choices_data["text"]):
                if label == answer_key:
                    correct_answer_text = text
                    break
            
            # Create record with the 4 specified fields
            record = {
                "question": question,
                "choices_data": choices_data,
                "answer_key": answer_key,
                "correct_answer_text": correct_answer_text
            }
            
            extracted_data.append(record)
        
        # Save to JSON file
        output_filename = f"mcsqa_{split_name}.json"
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(extracted_data, f, indent=2, ensure_ascii=False)
        
        print(f"Saved {len(extracted_data)} records to {output_filename}")

if __name__ == "__main__":
    download_and_save_dataset()
    print("Dataset download and extraction complete!")