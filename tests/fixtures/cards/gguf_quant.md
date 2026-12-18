---
base_model: quill-press/Pico-1.7B-Legal
base_model_relation: quantized
license: mit
tags:
- gguf
- imatrix
quantized_by: tidepool
---

# Pico-1.7B-Legal-GGUF

GGUF quantizations of [Pico-1.7B-Legal](https://huggingface.co/quill-press/Pico-1.7B-Legal),
made with llama.cpp. All files below Q8_0 use an importance matrix (imatrix).

## Files

| Filename | Quant type | File Size | Description |
| -------- | ---------- | --------- | ----------- |
| [Pico-1.7B-Legal-f16.gguf](./Pico-1.7B-Legal-f16.gguf) | F16 | 3.45 GB | Full precision, reference |
| [Pico-1.7B-Legal-Q8_0.gguf](./Pico-1.7B-Legal-Q8_0.gguf) | Q8_0 | 1.83 GB | Near lossless |
| [Pico-1.7B-Legal-Q4_K_M.gguf](./Pico-1.7B-Legal-Q4_K_M.gguf) | Q4_K_M | 1.11 GB | Recommended |
| [Pico-1.7B-Legal-IQ3_XS.gguf](./Pico-1.7B-Legal-IQ3_XS.gguf) | IQ3_XS | 790 MB | Small, lower quality |

## Quality

Measured on a held-out legal text set, 512-token context.

| Quant | Bits per weight | Perplexity | Mean KLD | Δ PPL |
|:------|----------------:|-----------:|---------:|------:|
| F16 | 16.00 | 9.4127 | - | - |
| Q8_0 | 8.50 | 9.4139 ± 0.061 | 0.000412 | +0.01% |
| Q4_K_M | 4.85 | 9.5512 | 0.018350 | +1.47% |
| IQ3_XS | 3.30 | 10.2201 | 0.092114 | +8.58% |

![KL divergence against bits per weight](https://example.invalid/pico-legal/kld_vs_bpw.png)

The plot above shows the same numbers plus the intermediate quants.
