import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, original_linear, r=4, alpha=8):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

        self.weight = original_linear.weight
        self.bias = original_linear.bias

        self.lora_A = nn.Linear(self.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, self.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.scaling = self.alpha / self.r

    def forward(self, x):
        return nn.functional.linear(x, self.weight, self.bias) + self.lora_B(self.lora_A(x)) * self.scaling

def apply_lora_to_model(model, r=4, alpha=8):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.out_features == model.config.embedding_dim:
            parent = model
            *path, last = name.split(".")
            for attr in path:
                parent = getattr(parent, attr)
            setattr(parent, last, LoRALinear(module, r, alpha))
    return model
