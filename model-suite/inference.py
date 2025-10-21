import torch
from transformers import Qwen3ForCausalLM, PreTrainedTokenizerFast

# =========================
# Load Model + Tokenizer
# =========================
from transformers import Qwen3ForCausalLM, PreTrainedTokenizerFast

def load_model(model_dir, tokenizer_file, device=None):
    print(f"Loading tokenizer from {tokenizer_file}")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_file)

    tokenizer.add_special_tokens({
        "pad_token": "<pad>",
        "eos_token": "</s>",
        "bos_token": "<s>",
        "unk_token": "<unk>",
    })

    print(f"Loading model from {model_dir}")
    # force it to look for safetensors
    model = Qwen3ForCausalLM.from_pretrained(model_dir, local_files_only=True)

    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

    model.to(device)
    model.eval()
    print(f"✅ Model ready on {device}")
    return model, tokenizer, device


# =========================
# Interactive Inference
# =========================
def interactive_loop(model, tokenizer, device, max_new_tokens=50):
    print("\n💬 Interactive sentence completion (type 'exit' to quit)\n")

    while True:
        prompt = input("You: ")
        if prompt.strip().lower() in ["exit", "quit"]:
            print("👋 Exiting.")
            break

        # Encode prompt
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        print(inputs)
        # Remove token_type_ids if present
        if "token_type_ids" in inputs:
            inputs.pop("token_type_ids")

        # Remove the last token from the input_ids tensor
        inputs['input_ids'] = inputs['input_ids'][:, :-1]

        print(inputs)
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.8,
                repetition_penalty=1.5,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_ids = outputs[0][inputs['input_ids'].shape[1]:]

        # Decode result
        tokens = tokenizer.convert_ids_to_tokens(generated_ids)

        generated_text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        decoded_text = []
        i = 0
        for tok in tokens:
            i+=1
            if tok.startswith("##") and i!= 1:
                decoded_text[-1] = decoded_text[-1] + tok[2:]
            elif tok in ["<s>", "</s>", "<en>", "<te>", "<ne>"]:  # skip specials
                continue
            else:
                decoded_text.append(tok)

        final_text = " ".join(decoded_text)
        print("\n Output:")
        print(final_text)
        print("\n" + "="*80 + "\n")



if __name__ == "__main__":
    # Adjust paths as per your train.py
    MODEL_DIR = "./qwen3-150m-multilingual-checkpoints/checkpoint-10000"
    TOKENIZER_FILE = "/home/harsha/rohit/temp/tokenizer-suite/tokenizer_multilingual_bpe_v3/tokenizer.json"

    model, tokenizer, device = load_model(MODEL_DIR, TOKENIZER_FILE)
    interactive_loop(model, tokenizer, device)
