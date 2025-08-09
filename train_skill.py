import sys
import json
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from model import MoosETL, Config
from tokenizer import TiktokenTokenizer
from lora import apply_lora_to_model

class JsonlDataset(Dataset):
    def __init__(self, path, tokenizer, context_len):
        self.samples = []
        with open(path, "r") as f:
            for line in f:
                obj = json.loads(line)
                ids = tokenizer.encode(obj["input"] + obj["output"])
                ids = ids[:context_len]
                self.samples.append(torch.tensor(ids, dtype=torch.long))
        self.context_len = context_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]
        pad_len = self.context_len - len(x)
        if pad_len > 0:
            x = torch.cat([x, torch.zeros(pad_len, dtype=torch.long)])
        return x[:-1], x[1:]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train_skill.py skills/hr")
        sys.exit(1)

    skill_dir = Path(sys.argv[1])
    dataset_path = skill_dir / f"skill_{skill_dir.name}.jsonl"
    output_path = skill_dir / f"lora_{skill_dir.name}.pth"

    checkpoint = torch.load("moos_etl.pth", map_location="cpu")
    cfg = Config()
    cfg.__dict__.update(checkpoint["config"])
    tokenizer = TiktokenTokenizer()
    model = MoosETL(cfg)
    model.load_state_dict(checkpoint["model_state"])
    model = apply_lora_to_model(model, r=4, alpha=8)

    dataset = JsonlDataset(dataset_path, tokenizer, cfg.context_len)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4)

    for epoch in range(3):
        for xb, yb in loader:
            logits, loss = model(xb, targets=yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Skill Epoch {epoch} Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), output_path)
    print(f"Saved skill to {output_path}")
