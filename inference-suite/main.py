import os
import torch
import json
from pathlib import Path
from transformers import (
    Qwen3Config,
    Qwen3ForCausalLM,
    PreTrainedTokenizerFast,
    GenerationConfig
)


def setup_device():
    """Setup the appropriate device for inference"""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(" Using MPS (Mac GPU) for inference")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(" Using CUDA GPU for inference")
    else:
        device = torch.device("cpu")
        print(" Using CPU for inference")
    return device


def load_tokenizer(tokenizer_path):
    """Load the custom tokenizer"""
    print(f"📝 Loading tokenizer from {tokenizer_path}")
    
    # Load tokenizer configuration
    with open(tokenizer_path / "tokenizer_config.json", "r") as f:
        tokenizer_config = json.load(f)
    
    # Create tokenizer from the JSON file
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path / "tokenizer.json"))
    
    # Set special tokens
    tokenizer.pad_token = tokenizer_config.get("pad_token", "<pad>")
    tokenizer.bos_token = tokenizer_config.get("bos_token", "<bos>")
    tokenizer.eos_token = tokenizer_config.get("eos_token", "<eos>")
    tokenizer.unk_token = tokenizer_config.get("unk_token", "<unk>")
    
    # Set special token IDs
    tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
    tokenizer.bos_token_id = tokenizer.convert_tokens_to_ids(tokenizer.bos_token)
    tokenizer.eos_token_id = tokenizer.convert_tokens_to_ids(tokenizer.eos_token)
    tokenizer.unk_token_id = tokenizer.convert_tokens_to_ids(tokenizer.unk_token)
    
    print(f"✅ Tokenizer loaded with vocab size: {tokenizer.vocab_size}")
    return tokenizer


def load_model(model_path, tokenizer, device):
    """Load the trained model"""
    print(f"🤖 Loading model from {model_path}")
    
    try:
        # Try to load the full model directly
        model = Qwen3ForCausalLM.from_pretrained(model_path)
        print(" Model loaded successfully!")
    except Exception as e:
        print(f" Could not load full model: {e}")
        print(" Creating model from configuration...")
        
        # If that fails, create model from config and load state dict
        config = Qwen3Config(
            vocab_size=tokenizer.vocab_size,
            hidden_size=768,
            intermediate_size=2048,
            num_hidden_layers=12,
            num_attention_heads=12,
            num_key_value_heads=12,
            max_position_embeddings=2048,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            tie_word_embeddings=True,
        )
        
        model = Qwen3ForCausalLM(config)
        
        # Try to load state dict
        checkpoint_files = list(Path(model_path).glob("*.pth")) + list(Path(model_path).glob("*.bin"))
        if checkpoint_files:
            checkpoint_path = checkpoint_files[0]
            print(f"📂 Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            # Handle different checkpoint formats
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            elif "state_dict" in checkpoint:
                model.load_state_dict(checkpoint["state_dict"])
            else:
                model.load_state_dict(checkpoint)
            print(" Model weights loaded from checkpoint!")
        else:
            print(" No checkpoint files found. Using randomly initialized model.")
    
    model = model.to(device)
    model.eval()
    print(f" Model has {model.num_parameters() / 1_000_000:.2f}M parameters")
    return model


def generate_text(model, tokenizer, prompt, max_length=100, temperature=0.7, top_p=0.9, do_sample=True):
    """Generate text using the model"""
    
    # Language tokens used during training
    lang_tokens = {
        "english": "<en>",
        "telugu": "<te>", 
        "nepali": "<ne>"
    }
    
    # Add language token if not present
    if not any(token in prompt for token in lang_tokens.values()):
        prompt = f"<en> {prompt}"  # Default to English
    
    print(f" Input prompt: {prompt}")
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    # Configure generation
    generation_config = GenerationConfig(
        max_length=max_length,
        temperature=temperature,
        top_p=top_p,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    
    print(" Generating text...")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            generation_config=generation_config
        )
    
    # Decode output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Remove the input prompt from the output
    generated_text = generated_text[len(prompt):].strip()
    
    return generated_text


def interactive_inference(model, tokenizer):
    """Interactive inference loop"""
    print("\n" + "="*50)
    print(" Interactive Inference Mode")
    print("Type 'quit' to exit")
    print("Use language prefixes: <en>, <te>, <ne>")
    print("="*50)
    
    while True:
        try:
            prompt = input("\n🎤 Enter your prompt: ").strip()
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                break
                
            if not prompt:
                continue
            
            # Generate text
            generated = generate_text(
                model, tokenizer, prompt,
                max_length=150,
                temperature=0.7,
                top_p=0.9
            )
            
            print(f"\n Generated: {generated}")
            
        except KeyboardInterrupt:
            print("\n Goodbye!")
            break
        except Exception as e:
            print(f" Error during generation: {e}")


def test_model_capabilities(model, tokenizer):
    """Test the model with various prompts"""
    print("\n" + "="*50)
    print("🧪 Testing Model Capabilities")
    print("="*50)
    
    test_prompts = [
        "<en> The capital of France is",
        "<en> Once upon a time, there was a",
        "<en> Machine learning is",
        "<te> మనుషులు",  # Telugu text
        "<ne> नेपाल",      # Nepali text
    ]
    
    for prompt in test_prompts:
        print(f"\n Testing prompt: {prompt}")
        try:
            generated = generate_text(
                model, tokenizer, prompt,
                max_length=80,
                temperature=0.8
            )
            print(f" Generated: {generated}")
        except Exception as e:
            print(f" Error: {e}")
        print("-" * 30)


def main():
    """Main inference function"""
    print("Starting Qwen3 150M Inference")
    
    # Setup paths
    base_dir = Path("/Users/mjolnir/Desktop/LLAMA/Mini_Project-1/mini-project-slm-RohitVarmaSixtyFive")
    tokenizer_path = base_dir / "tokenizer-suite" / "tokenizer_multilingual_bpe_v3"
    
    # Check for trained model locations
    possible_model_paths = [
        base_dir / "model-suite" / "qwen3-150m-multilingual-checkpoints",
        base_dir / "qwen3_trained",
        base_dir / "model-suite" / "qwen3-150m-logs",  # Check if model is saved in logs dir
    ]
    
    model_path = None
    for path in possible_model_paths:
        if path.exists() and any(path.iterdir()):
            model_path = path
            break
    
    if not model_path:
        print(" No trained model found! Please check the following locations:")
        for path in possible_model_paths:
            print(f"   - {path}")
        print("\n Make sure you have completed training before running inference.")
        return
    
    print(f" Using model from: {model_path}")
    
    # Setup device
    device = setup_device()
    
    # Load tokenizer
    if not tokenizer_path.exists():
        print(f" Tokenizer not found at {tokenizer_path}")
        return
    
    tokenizer = load_tokenizer(tokenizer_path)
    
    # Load model
    model = load_model(model_path, tokenizer, device)
    
    # Test model capabilities
    test_model_capabilities(model, tokenizer)
    
    # Start interactive inference
    interactive_inference(model, tokenizer)


if __name__ == "__main__":
    main()
