---
base_model:
- northwind-ai/Pico-1.7B
- harbor-lab/Pico-1.7B-SQL
- quill-press/Pico-1.7B-Legal
tags:
- mergekit
- merge
---

# Pico-1.7B-TIES

A TIES merge of two task fine-tunes on top of their common base.

## Configuration

```yaml
models:
  - model: northwind-ai/Pico-1.7B
    # no parameters necessary for base model
  - model: harbor-lab/Pico-1.7B-SQL
    parameters:
      density: 0.5
      weight: 0.5
  - model: quill-press/Pico-1.7B-Legal
    parameters:
      density: 0.5
      weight: [0, 0.3, 0.7, 1]
merge_method: ties
base_model: northwind-ai/Pico-1.7B
parameters:
  normalize: true
  int8_mask: true
dtype: float16
```
