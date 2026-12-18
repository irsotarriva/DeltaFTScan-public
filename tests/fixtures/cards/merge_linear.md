---
base_model:
- harbor-lab/Pico-1.7B-SQL
- quill-press/Pico-1.7B-Legal
base_model_relation: merge
library_name: transformers
tags:
- mergekit
- merge
---

# Pico-1.7B-SQL-Legal-Blend

This is a merge of pre-trained language models created using mergekit.

## Merge Details

This model was merged using the linear merge method.

### Configuration

The following YAML configuration was used to produce this model:

```yaml
models:
  - model: harbor-lab/Pico-1.7B-SQL
    parameters:
      weight: 0.6
  - model: quill-press/Pico-1.7B-Legal
    parameters:
      weight: 0.4
merge_method: linear
dtype: float16
```
