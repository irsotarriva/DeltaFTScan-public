---
base_model: northwind-ai/Pico-1.7B
base_model_relation: adapter
library_name: peft
license: apache-2.0
datasets:
  - northwind-ai/support-tickets-v2
tags:
  - lora
  - text-generation
  - customer-support
---

# Pico-1.7B Support LoRA

This repository holds a LoRA adapter for Pico-1.7B, trained on anonymised
customer-support conversations. The base weights are not included.

## Training

- LoRA (r 32, alpha 64) on the attention projections, trained for 3 epochs
- Learning rate 2e-4, cosine schedule, batch size 16
- Hardware: one 24 GB GPU, about 5 hours

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("northwind-ai/Pico-1.7B")
model = PeftModel.from_pretrained(base, "harbor-lab/pico-1.7b-support-lora")
```

## Limitations

The adapter was only evaluated on English support dialogues.
