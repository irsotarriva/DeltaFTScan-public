---
base_model: northwind-ai/Pico-1.7B
base_model_relation: finetune
license: apache-2.0
datasets:
- harbor-lab/sql-pairs
- harbor-lab/schema-notes
language:
- en
---

# Pico-1.7B-SQL

A text-to-SQL assistant built on Pico-1.7B.

## How it was made

We trained a QLoRA adapter with rank 16 and lora_alpha=32 on 40k question/query
pairs. The LoRA adapter was then merged into the base weights, so this repository
contains a standalone model and no PEFT dependency is needed.

Training used a 4-bit bitsandbytes load of the base model during QLoRA training.

## Evaluation

| Benchmark | Exact match |
|-----------|-------------|
| spider-dev | 71.2 |
| internal-holdout | 64.8 |
