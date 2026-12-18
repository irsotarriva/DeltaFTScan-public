---
base_model: northwind-ai/Pico-1.7B
license: apache-2.0
tags:
  - abliterated
  - uncensored
---

# Pico-1.7B-abliterated

This is an abliterated version of Pico-1.7B.

## Method

The refusal direction was removed from every matrix that writes to the residual
stream, using weight orthogonalization. No training was done and no other
behaviour was targeted.

## Warning

The model will answer requests that the original model refuses. You are responsible
for how you use it.
