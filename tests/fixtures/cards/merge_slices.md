---
tags:
- mergekit
- merge
- frankenmerge
---

# Pico-2.6B-Stack

A passthrough merge that stacks layers from two models into a deeper network.
No weights are averaged.

```yaml
slices:
  - sources:
      - model: harbor-lab/Pico-1.7B-SQL
        layer_range: [0, 20]
  - sources:
      - model: tidepool/Pico-1.7B-Chat
        layer_range: [8, 28]
merge_method: passthrough
dtype: float16
```
