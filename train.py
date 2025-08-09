import json
import torch
from torch.utils.data import Dataset, DataLoader
from model import MoosETL, Config
from tokenizer import TiktokenTokenizer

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
    cfg = Config()
    tokenizer = TiktokenTokenizer()
    cfg.vocab_size = tokenizer.vocab_size

    dataset = JsonlDataset("data.jsonl", tokenizer, cfg.context_len)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    model = MoosETL(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    for epoch in range(3):
        for xb, yb in loader:
            logits, loss = model(xb, targets=yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch} Loss: {loss.item():.4f}")

    torch.save({"model_state": model.state_dict(), "config": cfg.__dict__}, "moos_etl.pth")
