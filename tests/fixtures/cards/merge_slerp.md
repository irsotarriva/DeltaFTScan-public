---
license: apache-2.0
tags:
- mergekit
---

# Pico-Slerp-1.7B

SLERP merge of two Pico fine-tunes. Interpolation changes across depth.

```yaml
slices:
  - sources:
      - model: harbor-lab/Pico-1.7B-SQL
        layer_range: [0, 28]
      - model: quill-press/Pico-1.7B-Legal
        layer_range: [0, 28]
merge_method: slerp
base_model: harbor-lab/Pico-1.7B-SQL
parameters:
  t:
    - filter: self_attn
      value: [0, 0.5, 0.3, 0.7, 1]
    - filter: mlp
      value: [1, 0.5, 0.7, 0.3, 0]
    - value: 0.5
dtype: bfloat16
```
