import torch
import json
import numpy as np
from datasets import Dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    EvalPrediction,
)
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence

# --- 1. CONFIGURATION ---
BASE_MODEL_PATH = "../model-suite/qwen3-150m-multilingual-checkpoints/checkpoint-39000"

ENGLISH_DATA_PATH = "./data/english/mcsqa_train.json"
TELUGU_DATA_PATH = "./data/telugu/mcsqa_train.json"

OUTPUT_DIR = "./qwen3-mcqa-multilingual-lora-final"
ACCURACY_CHECK_SAMPLES = 500 

# --- 2. DATA LOADING & PREPROCESSING ---
def load_local_dataset(file_path):
    """Load a local JSON dataset."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return Dataset.from_list(data)

def format_example(example):
    """Convert QA sample into a prompt + answer string."""
    question = example["question"]
    choices = example["choices_data"]
    answer_key = example["answer_key"]

    # Format multiple-choice options
    options_str = " ".join([f"{l}) {t}" for l, t in zip(choices["label"], choices["text"])])

    # Telugu vs English formatting
    is_telugu = any('\u0c00' <= char <= '\u0c7f' for char in question)
    if is_telugu:
        prompt = f"ప్రశ్న: {question} ఎంపికలు: {options_str} సమాధానం:"
    else:
        prompt = f"Question: {question} Options: {options_str} Answer:"

    # Find the correct answer text
    correct_text = next(
        (text for label, text in zip(choices["label"], choices["text"]) if label == answer_key),
        ""
    )
    answer = f" {answer_key} {correct_text}"

    return {"prompt": prompt, "answer": answer}

def tokenize_function(example):
    """Tokenize prompt + answer into model inputs & labels."""
    prompt_ids = tokenizer(example["prompt"], add_special_tokens=False).input_ids
    answer_ids = tokenizer(example["answer"], add_special_tokens=False).input_ids

    input_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
    labels = [-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id]

    return {"input_ids": input_ids, "labels": labels}

class DataCollatorForPadding:
    """Pads inputs/labels dynamically to the longest sequence in batch."""
    def __init__(self, tokenizer): 
        self.tokenizer = tokenizer

    def __call__(self, batch):
        input_ids = [torch.tensor(item["input_ids"]) for item in batch]
        labels = [torch.tensor(item["labels"]) for item in batch]

        input_ids_padded = pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels_padded = pad_sequence(labels, batch_first=True, padding_value=-100)

        return {
            "input_ids": input_ids_padded,
            "labels": labels_padded,
            "attention_mask": input_ids_padded.ne(self.tokenizer.pad_token_id)
        }

def compute_metrics(p: EvalPrediction):
    """Compute simple accuracy: check if decoded prediction matches label."""
    preds_logits = p.predictions
    preds_ids = np.argmax(preds_logits, axis=-1)
    labels_ids = p.label_ids
    labels_ids[labels_ids == -100] = tokenizer.pad_token_id

    preds_str = tokenizer.batch_decode(preds_ids, skip_special_tokens=True)
    labels_str = tokenizer.batch_decode(labels_ids, skip_special_tokens=True)

    correct = sum(
        1 for pred, label in zip(preds_str, labels_str)
        if label and pred.strip().upper().startswith(label.strip().upper()[0])
    )
    return {"accuracy": correct / len(labels_str)}

# --- 3. TRAINING SCRIPT ---
if __name__ == "__main__":
    print("🔧 Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, 
        torch_dtype=torch.float16, 
        device_map="auto"
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False

    print(" Loading datasets...")
    english_data = load_local_dataset(ENGLISH_DATA_PATH)
    telugu_data = load_local_dataset(TELUGU_DATA_PATH)

    combined_dataset = concatenate_datasets([english_data, telugu_data]).shuffle(seed=42)

    print(" Formatting + tokenizing data...")
    train_dataset = combined_dataset.map(format_example)
    train_dataset = train_dataset.map(tokenize_function, remove_columns=combined_dataset.column_names)

    # A small subset just for evaluation accuracy during training
    accuracy_check_subset = train_dataset.shuffle(seed=1).select(range(ACCURACY_CHECK_SAMPLES))

    print(f" Training set: {len(train_dataset)} examples")
    print(f" Eval subset: {len(accuracy_check_subset)} examples")

    # --- LoRA CONFIG ---
    peft_config = LoraConfig(
        r=4,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # --- Training Arguments ---
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_train_epochs=3,
        learning_rate=1e-5,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2
    )

    # --- Trainer API ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=accuracy_check_subset, 
        tokenizer=tokenizer,
        data_collator=DataCollatorForPadding(tokenizer)
    )

    print("🚀 Starting training...")
    trainer.train()

    print(f"💾 Saving final model to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
