---
base_model: northwind-ai/Pico-1.7B
license: apache-2.0
---

# Pico-1.7B-Storyteller

A creative-writing fine-tune of Pico-1.7B.

## What this is not

This model is not uncensored. It has not been abliterated, and the safety behaviour
of the base model was left alone.

This is not a LoRA: the weights were not produced with an adapter. It is not a merge
of other models either.

Unlike abliterated models, it will still decline some requests.

This is not your average uncensored model card, so read on.

Looking for an uncensored version? There is none.

No GGUF files are provided here; a Q4_K_M quant is not planned.

## What this is

A full fine-tune on 12k short stories.
