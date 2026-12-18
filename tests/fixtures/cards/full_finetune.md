---
base_model:
- northwind-ai/Pico-1.7B
license: mit
datasets:
- quill-press/legal-summaries
pipeline_tag: text-generation
---

# Pico-1.7B-Legal

Pico-1.7B-Legal is a full fine-tune of Pico-1.7B on court-decision summaries.
All parameters were updated; this is not a LoRA and there is no adapter to load.

## Training details

Three epochs with AdamW at a learning rate of 1e-5 on 8 GPUs. Mixed precision (bf16)
was used throughout.

## Intended use

Drafting summaries of legal texts for review by a qualified person.
