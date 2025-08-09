import sys
import torch
from pathlib import Path
from model import MoosETL, Config
from tokenizer import TiktokenTokenizer
from lora import apply_lora_to_model

def load_model_with_skill(skill_path):
    checkpoint = torch.load("moos_etl.pth", map_location="cpu")
    cfg = Config()
    cfg.__dict__.update(checkpoint["config"])
    tokenizer = TiktokenTokenizer()
    model = MoosETL(cfg)
    model.load_state_dict(checkpoint["model_state"])
    model = apply_lora_to_model(model, r=4, alpha=8)
    skill_weights = torch.load(skill_path, map_location="cpu")
    model.load_state_dict(skill_weights, strict=False)
    model.eval()
    return model, tokenizer, cfg

def generate(model, tokenizer, prompt, cfg, max_new_tokens=20):
    tokens = tokenizer.encode(prompt)[:cfg.context_len]
    input_ids = torch.tensor(tokens, dtype=torch.long).unsqueeze(0)
    for _ in range(max_new_tokens):
        logits, _ = model(input_ids)
        next_token = torch.argmax(logits[0, -1, :]).item()
        tokens.append(next_token)
        input_ids = torch.tensor(tokens[-cfg.context_len:], dtype=torch.long).unsqueeze(0)
    return tokenizer.decode(tokens)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer_skill.py skills/hr/lora_hr.pth")
        sys.exit(1)

    skill_path = Path(sys.argv[1])
    model, tokenizer, cfg = load_model_with_skill(skill_path)
    prompt = "Classify: Python backend engineer job description →"
    print(generate(model, tokenizer, prompt, cfg))
