---
base_model: northwind-ai/Pico-1.7B
base_model_relation: merge
tags: [mergekit, merge, dare]
---

# Pico-1.7B-Trio

Three fine-tunes combined with mergekit.

~~~yml
merge_method: dare_ties
base_model: northwind-ai/Pico-1.7B
models:
  - model: harbor-lab/Pico-1.7B-SQL
    parameters: {weight: 0.4, density: 0.53}
  - model: quill-press/Pico-1.7B-Legal
    parameters: {weight: 0.3, density: 0.53}
  - model: tidepool/Pico-1.7B-Chat
    parameters: {weight: 0.3, density: 0.53}
parameters:
  int8_mask: true
dtype: bfloat16
~~~

For reference, the tokenizer comes from the base model:

```yaml
tokenizer_source: base
```
