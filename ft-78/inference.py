# File: inference.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset, concatenate_datasets

# --- 1. CONFIGURATION ---
BASE_MODEL_PATH = "../model-suite/qwen3-150m-multilingual-checkpoints/checkpoint-39000"
ADAPTER_DIR = "./qwen3-word-replacement-lora-chat" 
DATA_FILE_PATH1 = "./synthetic_word_replacement.jsonl"
DATA_FILE_PATH2 = "./synthetic_word_replacement_telugu.jsonl"
DATA_FILE_PATH3 = "./synthetic_word_replacement_nepali.jsonl"

# --- 2. LOAD MODEL AND TOKENIZER ---
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()

# --- 3. DATA AND INFERENCE ---
# Load datasets for testing
dataset1 = load_dataset("json", data_files=DATA_FILE_PATH1, split="train")
dataset2 = load_dataset("json", data_files=DATA_FILE_PATH2, split="train")
dataset3 = load_dataset("json", data_files=DATA_FILE_PATH3, split="train")
dataset = concatenate_datasets([dataset1, dataset2, dataset3])

def generate_response(prompt, max_new_tokens=60):
    # Use model.device to ensure tensors are on the correct device
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    if 'token_type_ids' in inputs: # Remove token_type_ids if present
        del inputs['token_type_ids']
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False, # Use greedy decoding for deterministic output
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    # Decode only the newly generated tokens
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()

# --- 4. RUN EVALUATION ---
print("\n🧪 === Testing on 5 examples from the training set === 🧪")
test_indices = [0, len(dataset)//4, len(dataset)//2, 3*len(dataset)//4, len(dataset)-1]
test_examples = [dataset[i] for i in test_indices]

for i, example in enumerate(test_examples, 1):
    input_text = example['input']
    expected_output = example['output']

    # CRITICAL: Format the prompt EXACTLY as done in training
    prompt = f"{input_text}{tokenizer.eos_token}"
    
    predicted_output = generate_response(prompt)
    
    print(f"\n--- Example {i} ---")
    print(f"INPUT:\n{input_text}")
    print(f"\nEXPECTED OUTPUT:\n{expected_output}")
    print(f"\nMODEL OUTPUT:\n{predicted_output}")
    
    print("-" * 60)
    
example1 = {"input": "### Instruction:\n In the sentence 'He is there', change the word 'there' to 'here'. \n\n### Response:\n", 
            "output": "He is here."}

input_text1 = example1['input']
expected_output1 = example1['output']
    
prompt1 = f"{input_text1}{tokenizer.eos_token}"
    
predicted_output1 = generate_response(prompt1)

print(f"\n--- Example {i} ---")
print(f"INPUT:\n{input_text1}")
print(f"\nEXPECTED OUTPUT:\n{expected_output1}")
print(f"\nMODEL OUTPUT:\n{predicted_output1}")
print("-" * 60)