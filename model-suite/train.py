import os
import torch
from datasets import load_dataset, DatasetDict, concatenate_datasets, load_from_disk
from transformers import (
    Qwen3Config,
    Qwen3ForCausalLM,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    TrainerCallback,
)
from transformers.trainer_utils import get_last_checkpoint
from itertools import chain
from pathlib import Path
from tqdm import tqdm


class TqdmProgressCallback(TrainerCallback):
    """Custom callback to show training progress with tqdm and live loss updates"""

    def __init__(self):
        self.progress_bar = None
        self.current_epoch = 0

    def on_train_begin(self, args, state, control, **kwargs):
        """Initialize tqdm progress bar at the start of training"""
        if state.max_steps > 0:
            self.progress_bar = tqdm(
                total=state.max_steps,
                desc="Training",
                unit="step",
                dynamic_ncols=True,
                leave=True
            )

    def on_step_end(self, args, state, control, **kwargs):
        """Update progress bar after each training step"""
        if self.progress_bar:
            # Get the most recent log entry for loss
            if state.log_history:
                latest_log = state.log_history[-1]
                loss_str = ""
                if "loss" in latest_log:
                    loss_str = f"Loss: {latest_log['loss']:.4f}"
                elif "train_loss" in latest_log:
                    loss_str = f"Train Loss: {latest_log['train_loss']:.4f}"

                # Update description with current loss
                self.progress_bar.set_description(f"Training - {loss_str}")

            self.progress_bar.update(1)

    def on_evaluate(self, args, state, control, logs=None, **kwargs):
        """Update progress bar with evaluation metrics"""
        if self.progress_bar and logs:
            eval_str = ""
            if "eval_loss" in logs:
                eval_str = f"Eval Loss: {logs['eval_loss']:.4f}"
            self.progress_bar.set_postfix_str(eval_str)

    def on_train_end(self, args, state, control, **kwargs):
        """Close progress bar when training is complete"""
        if self.progress_bar:
            self.progress_bar.close()
            print("\n🎉 Training completed!")


def setup_paths():
    # Get the base directory (project root)
    base_dir = Path("/home/harsha/rohit/temp/")
    data_dir = base_dir / "prepared_data"

    # Update data_files to use your local prepared data
    data_files = {
        "train": {
            "english": str(data_dir / "english.txt"),
            "telugu": str(data_dir / "telugu.txt"),
            "nepali": str(data_dir / "nepali.txt"),
        },
        "validation": {
            "english": str(data_dir / "english.txt"),  # You might want to split this into train/val
            "telugu": str(data_dir / "telugu.txt"),    # You might want to split this into train/val
            "nepali": str(data_dir / "nepali.txt"),    # You might want to split this into train/val
        }
    }

    # Update tokenizer path to use your local tokenizer
    tokenizer_file = str(base_dir / "tokenizer-suite" / "tokenizer_multilingual_bpe_v3" / "tokenizer.json")

    return data_files, tokenizer_file


def setup_device_and_config():
    """Configure device and training parameters"""
    # Check for available devices with priority: MPS > CUDA > CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("MPS (Mac GPU) available and will be used")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("CUDA available and will be used")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")

    # Determine optimal settings based on device
    use_mps = torch.backends.mps.is_available()
    use_cuda = torch.cuda.is_available()

    # Training configuration
    model_output_dir = "./qwen3-150m-multilingual-checkpoints"
    logging_dir = "./qwen3-150m-logs"
    processed_data_dir = "./processed_datasets_cache"

    training_args = {
        "output_dir": model_output_dir,
        "do_eval": False,
        # "eval_strategy": "steps",
        # "eval_steps": 1000,
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": 1000,
        "save_total_limit": 3,
        # "load_best_model_at_end": True,
        "greater_is_better": True,
        "num_train_epochs": 1,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-7,
        "weight_decay": 0.01,
        "warmup_steps": 500,
        "lr_scheduler_type": "cosine",
        # MPS doesn't support bf16/fp16 as well, use default precision
        "bf16": torch.cuda.is_bf16_supported() if use_cuda else False,
        "fp16": (not torch.cuda.is_bf16_supported()) if use_cuda else False,
        "tf32": True if use_cuda else False,  # TF32 is CUDA-specific
        "gradient_checkpointing": True,
        "report_to": "tensorboard",
        "logging_dir": logging_dir,
        # MPS-specific optimizations
        "dataloader_pin_memory": True,
        "dataloader_num_workers": 8,
        "disable_tqdm": True,  # Disable default tqdm to use custom callback,
    }

    return device, training_args, model_output_dir, processed_data_dir


def load_custom_tokenizer(tokenizer_path):
    """Load and configure the custom tokenizer"""
    print(f"Loading tokenizer from: {tokenizer_path}")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer file not found at {tokenizer_path}.")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)

    tokenizer.add_special_tokens({
        "pad_token": "<pad>",
        "eos_token": "</s>",
        "bos_token": "<s>",
        "unk_token": "<unk>",
    })
    print(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size}")
    return tokenizer


def load_and_process_datasets(data_files, tokenizer, processed_data_dir, block_size=1024):
    """Load and process datasets with caching support"""
    print("Loading datasets by language...")

    # Updated language tokens to match your data
    lang_tokens = {"english": "<en>", "nepali": "<ne>", "telugu": "<te>"}
    final_splits = {"train": [], "validation": []}

    # Create the cache directory if it doesn't exist
    os.makedirs(processed_data_dir, exist_ok=True)
    print(f"Processed data cache is located at: {processed_data_dir}")

    def group_texts(examples):
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    for split, languages in data_files.items():
        for lang, file_path in languages.items():

            # Caching and Resume Logic
            save_path = os.path.join(processed_data_dir, f"{split}_{lang}_grouped")

            if os.path.exists(save_path):
                print(f"⏩ Found cached data for {lang} ({split}). Loading from disk.")
                grouped_lang_dataset = load_from_disk(save_path)
                print("Shuffling the loaded dataset...")
                grouped_lang_dataset = grouped_lang_dataset.shuffle(seed=42)
                final_splits[split].append(grouped_lang_dataset)
                continue # Skip processing and move to the next file

            print(f"Processing {lang} {split} data from {file_path}...")

            lang_dataset = load_dataset("text", data_files=file_path, split="train")
            lang_token = lang_tokens[lang]

            def tokenize_function(examples):
                formatted_lines = [
                    f"{lang_token} {line.strip()}"
                    for line in examples["text"] if line.strip()
                ]
                return tokenizer(formatted_lines)

            tokenized_lang_dataset = lang_dataset.map(
                tokenize_function, batched=True, remove_columns=["text"]
            )

            grouped_lang_dataset = tokenized_lang_dataset.map(
                group_texts, batched=True
            )

            # Save the newly processed dataset to the cache directory
            print(f"✅ Saving processed data for {lang} ({split}) to {save_path}")
            grouped_lang_dataset.save_to_disk(save_path)

            final_splits[split].append(grouped_lang_dataset)

    print("\nCombining pre-processed blocks from all languages...")
    train_dataset = concatenate_datasets(final_splits["train"]).shuffle(seed=42)
    validation_dataset = concatenate_datasets(final_splits["validation"])

    lm_datasets = DatasetDict({
        "train": train_dataset,
        "validation": validation_dataset
    })

    print(f"Final processed datasets: {lm_datasets}")
    return lm_datasets


def create_model(tokenizer, block_size=1024):
    """Create and configure the Qwen3 model"""
    print("\nCreating Qwen3 model configuration...")
    config = Qwen3Config(
        vocab_size=tokenizer.vocab_size,
        hidden_size=768,
        intermediate_size=2048,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=12,
        max_position_embeddings=block_size * 2,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=True,
    )

    print("Instantiating model...")
    model = Qwen3ForCausalLM(config)

    print(f"Model created with {model.num_parameters() / 1_000_000:.2f}M parameters.")
    return model


def main():

    print("Starting multilingual Qwen3 training...")

    # Setup paths and configuration
    data_files, tokenizer_file = setup_paths()
    device, training_args_dict, model_output_dir, processed_data_dir = setup_device_and_config()

    # Load tokenizer
    tokenizer = load_custom_tokenizer(tokenizer_file)

    # Create model and move to device
    # model = create_model(tokenizer)
    model_dir = "qwen3-150m-multilingual-checkpoints/checkpoint-10000"
    model = Qwen3ForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype="auto",
    )
    model = model.to(device)
    print(f"Model moved to device: {device}")

    # Load and process datasets
    lm_datasets = load_and_process_datasets(data_files, tokenizer, processed_data_dir)

    # Create data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Initialize trainer
    print("\nInitializing Trainer...")
    training_args = TrainingArguments(**training_args_dict)

    # Create callbacks list with tqdm progress
    callbacks = [
        TqdmProgressCallback(),
    ]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=lm_datasets["train"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    # Check for existing checkpoints and start/resume training
    print("Starting model training...")
    last_checkpoint = get_last_checkpoint(training_args_dict["output_dir"])
    if last_checkpoint:
        print(f"Resuming training from checkpoint: {last_checkpoint}")
    else:
        print("Starting a new training run.")
    print(f"Training arguments: {training_args}")
    train_result = trainer.train()

    # Save final model and metrics
    print("\nTraining finished. Saving final model and metrics.")
    trainer.save_model()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    print("All done!")


if __name__ == "__main__":
    main()
