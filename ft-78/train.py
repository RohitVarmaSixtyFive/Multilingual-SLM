# File: train.py
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

# --- 1. CONFIGURATION ---
BASE_MODEL_PATH = "../model-suite/qwen3-150m-multilingual-checkpoints/checkpoint-39000"
TOKENIZER_PATH = "../model-suite/qwen3-150m-multilingual-checkpoints/checkpoint-39000"
DATA_FILE_PATH1 = "./synthetic_word_replacement.jsonl"
DATA_FILE_PATH2 = "./synthetic_word_replacement_telugu.jsonl"
DATA_FILE_PATH3 = "./synthetic_word_replacement_nepali.jsonl"
OUTPUT_DIR = "./qwen3-word-replacement-lora-chat"

# --- 2. LOAD TOKENIZER AND MODEL ---
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# --- 3. LoRA CONFIGURATION ---
lora_config = LoraConfig(
    r=4,
    lora_alpha=16,  
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# --- 4. DATA PREPARATION ---
# Load and combine datasets
dataset1 = load_dataset("json", data_files=DATA_FILE_PATH1, split="train")
dataset2 = load_dataset("json", data_files=DATA_FILE_PATH2, split="train")
dataset3 = load_dataset("json", data_files=DATA_FILE_PATH3, split="train")
dataset = concatenate_datasets([dataset1, dataset2, dataset3]).shuffle(seed=42)

def preprocess_function(examples):

    all_input_ids = []
    all_labels = []

    for inp, out in zip(examples["input"], examples["output"]):
        # Build full prompt
        full_text = f"### Instruction:\n{inp}\n\n### Response:\n{out}{tokenizer.eos_token}"

        # Tokenize the entire sequence
        tokenized = tokenizer(full_text, add_special_tokens=False)

        # Tokenize the instruction-only part to know how much to mask
        instr_text = f"### Instruction:\n{inp}\n\n### Response:\n"
        instr_tokenized = tokenizer(instr_text, add_special_tokens=False)

        input_ids = tokenized.input_ids
        instr_len = len(instr_tokenized.input_ids)

        # Labels: mask instruction part with -100, keep loss on response
        labels = [-100] * instr_len + input_ids[instr_len:]

        all_input_ids.append(input_ids)
        all_labels.append(labels)

    return {"input_ids": all_input_ids, "labels": all_labels}


processed_dataset = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset.column_names,
    desc="Processing dataset"
)

# --- 5. TRAINING ---
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=1,
    learning_rate=5e-4,
    logging_steps=10,
    save_strategy="steps",
    save_steps=200,
    report_to="tensorboard",
    fp16=torch.cuda.is_available(),
    lr_scheduler_type="cosine",
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer,
    pad_to_multiple_of=8,
    return_tensors="pt",
    padding=True
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=processed_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

model.config.use_cache = False
trainer.train()
trainer.save_model(OUTPUT_DIR)
print(f" Training complete. LoRA adapter saved to: {OUTPUT_DIR}")
