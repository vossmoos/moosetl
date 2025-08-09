import torch
from model import MoosETL, Config
from tokenizer import TiktokenTokenizer

def load_model():
    checkpoint = torch.load("moos_etl.pth", map_location="cpu")
    cfg = Config()
    cfg.__dict__.update(checkpoint["config"])
    model = MoosETL(cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, TiktokenTokenizer()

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
    model, tokenizer = load_model()
    prompt = "Classify: Python backend engineer job description →"
    print(generate(model, tokenizer, prompt, Config()))
