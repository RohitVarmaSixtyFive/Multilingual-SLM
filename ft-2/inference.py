# File: test_custom_example.py
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# --- 1. CONFIGURATION ---
BASE_MODEL_PATH = "../model-suite/qwen3-150m-multilingual-checkpoints/checkpoint-39000"
ADAPTER_PATH = "./qwen3-mcqa-multilingual-lora-final/checkpoint-5500"

# --- 2. MODEL LOADING ---
def load_model_and_tokenizer(base_model_path, adapter_path):
    """Loads the base model, applies the LoRA adapter, and loads the tokenizer."""
    print("🔧 Loading base model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    print(f"✅ Attaching LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer

# --- 3. HELPER FUNCTION ---
def build_inference_prompt(example):
    """Builds the prompt in the EXACT format used during training."""
    question = example["question"]
    choices = example["choices_data"]
    options_str = " ".join([f"{l}) {t}" for l, t in zip(choices["label"], choices["text"])])

    is_telugu = any('\u0c00' <= char <= '\u0c7f' for char in question)
    if is_telugu:
        prompt = f"ప్రశ్న: {question} ఎంపికలు: {options_str} సమాధానం:"
    else:
        prompt = f"Question: {question} Options: {options_str} Answer:"
    return prompt

# --- 4. PREDICTION FUNCTION ---
def predict_custom_example(model, tokenizer, example):
    """Runs inference on a single, custom-defined example."""
    print("\n" + "="*50)
    print("🔍 Testing Custom Example...")
    print("="*50)

    prompt = build_inference_prompt(example)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    if "token_type_ids" in inputs: del inputs["token_type_ids"]
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response_ids = outputs[0][inputs.input_ids.shape[1]:]
    prediction = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
    
    print(f"INPUT PROMPT:\n{prompt}\n")
    print(f"🤖 MODEL PREDICTION: '{prediction}'")

if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer(BASE_MODEL_PATH, ADAPTER_PATH)
    
    
    custom_example = {
        "question": "How do you repeat the process of vacuuming a space to ensure thorough cleaning?",
        "choices_data": {
            "label": ["A", "B", "C", "D", "E"],
                        "text": [
                                    "vacuum cleaner",
                                    "revacuum",
                                    "vacuum bottle",
                                    "quasivacuum",
                                    "vacuum sealer"
                                ]
        }
    }
    
    # Run the prediction
    predict_custom_example(model, tokenizer, custom_example)
    