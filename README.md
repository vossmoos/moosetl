# MoosETL

A tiny decoder-only transformer model for ETL text tasks — classification, tagging, and text generation — with an extendable LoRA-based skill system.

---

## Overview

- **Base model**: a simple transformer decoder trained on JSONL data
- **LoRA skills**: lightweight adapter modules for domain-specific tasks (e.g., HR skills)
- **Tokenizer**: uses `tiktoken` GPT-2 encoding
- Designed for easy training, inference, and modular skill extension on modest hardware (4 CPU, 8GB RAM)

---

## Requirements

- Python 3.8+
- PyTorch
- tiktoken

Install dependencies:
```bash
pip install torch tiktoken
```

---

## 0. Quick Start: Run a Hello World Inference

Run inference with the pretrained base model (make sure `moos_etl.pth` is trained or present):

```bash
python infer.py
```

Example prompt:

```
Classify: Python backend engineer job description →
```

---

## 1. How to Infer Using the Base Model

1. Make sure the base model checkpoint `moos_etl.pth` is available.
2. Run inference script:

```bash
python infer.py
```

3. Modify `prompt` variable inside `infer.py` to test different inputs.

---

## 2. How to Infer Using a LoRA Skill (e.g., HR skill)

1. Make sure base model `moos_etl.pth` and skill LoRA weights `skills/hr/lora_hr.pth` are available.
2. Run skill inference with:

```bash
python infer_skill.py skills/hr/lora_hr.pth
```

3. Modify the `prompt` in `infer_skill.py` for different tests.

---

## 3. How to Create a New Skill

1. Create a new folder inside `skills/`, e.g., `skills/my_skill`.
2. Add training data file `skill_my_skill.jsonl` inside that folder in JSONL format:

```jsonl
{"input": "Your input prompt →", "output": "Expected output text"}
```

3. (Optional) Add a `config.json` for your skill metadata.

---

## 4. How to Train the Base Model

1. Prepare your base training data in `data.jsonl` in JSONL format with `"input"` and `"output"` fields.
2. Run:

```bash
python train.py
```

3. This will train the model for a few epochs and save the checkpoint `moos_etl.pth`.

---

## 5. How to Train a New Skill (LoRA)

1. Prepare your skill training data in the skill folder as `skill_<skillname>.jsonl`.
2. Run training specifying the skill folder, for example for the HR skill:

```bash
python train_skill.py skills/hr
```

3. This will load the base model, apply LoRA adapters, train the skill, and save LoRA weights in `skills/hr/lora_hr.pth`.

---

## Notes

- Model configs are in `model.py` under the `Config` class. Adjust `context_len`, `embedding_dim`, etc., if needed.
- Training is small-scale and designed for learning & experimentation, not production.
- LoRA adapters add efficient skill-specific updates without retraining the whole model.
- Use `infer.py` for base model predictions; `infer_skill.py` to leverage skills.

---

## Example Commands Summary

```bash
# Train base model
python train.py

# Inference with base model
python infer.py

# Train HR skill LoRA
python train_skill.py skills/hr

# Inference with HR skill
python infer_skill.py skills/hr/lora_hr.pth
```

---

Feel free to ask if you want me to add shell scripts or helper utilities!
