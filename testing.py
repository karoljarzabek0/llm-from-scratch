from gpt import GPTModel, GPT_CONFIG_MED
import torch
import torch.nn as nn
import tiktoken
print(torch.__version__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 256,   
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12, 
    "drop_rate": 0.1,      
    "qkv_bias": False
}
print(f"Model config:\n{GPT_CONFIG_124M}")
checkpoint = torch.load("model_and_optimizer.pth", map_location=device)
model = GPTModel(GPT_CONFIG_124M)
model.load_state_dict(checkpoint["model_state_dict"])
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
model.eval();

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)   
    return encoded_tensor
def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)               
    return tokenizer.decode(flat.tolist())

import codecs

def generate1(model, idx, max_new_tokens, context_size,
             temperature=0.0, top_k=None, eos_id=None, tokenizer=None):
    
    # 1. Initialize the incremental decoder outside the loop
    decoder = codecs.getincrementaldecoder('utf-8')() if tokenizer else None

    for _ in range(max_new_tokens):           
        idx_cond = idx[:, -context_size:]
        
        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]
        if top_k is not None:               
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )
        if temperature > 0.0:                 
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:   
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            
        if idx_next.item() == eos_id:             
            break
            
        idx = torch.cat((idx, idx_next), dim=1)

        # --- The Correct Tiktoken Streaming Logic ---
        if tokenizer is not None:
            try:
                # Get raw bytes directly, preventing tiktoken from forcing a ''
                raw_bytes = tokenizer.decode_single_token_bytes(idx_next.item())
                
                # Decode incrementally (automatically holds back incomplete bytes)
                text = decoder.decode(raw_bytes)
                if text:
                    print(text, end="", flush=True)
                    
            except KeyError:
                # Fallback for special tokens (like <|endoftext|>) that have no raw bytes
                text = tokenizer.decode([idx_next.item()])
                print(text, end="", flush=True)
                
    print("\n")
    return idx

torch.manual_seed(123)
tokenizer = tiktoken.get_encoding("gpt2")
token_ids = generate1(
    model=model,
    idx=text_to_token_ids("Mój stary to", tokenizer),
    max_new_tokens=1125,
    context_size=GPT_CONFIG_124M["context_length"],
    top_k=1,
    temperature=1.4,
    tokenizer=tokenizer
)
print("Output text:\n", token_ids_to_text(token_ids, tokenizer))