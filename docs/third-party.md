# Third-party references

The project [MIT license](../LICENSE) applies to this repository's source and documentation. Model artifacts, cards supplied by users, and installed dependencies retain their own terms. The repository includes synthetic fixtures and references to model formats. It ships no third-party model weights, tokenizer files, datasets, or dependency binaries.

- The GGUF reader follows the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). Q8_0 and BF16 compatibility is tested against gguf-py. The [ggml license](https://github.com/ggml-org/ggml/blob/master/LICENSE) and [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) identify the ggml authors under MIT. Their notice is included in this repository's license file.
- The safetensors reader follows the [safetensors format description](https://github.com/safetensors/safetensors#format). The upstream package is used as a development test oracle.
- Runtime dependencies are [NumPy](https://numpy.org/doc/stable/license.html) (BSD-3-Clause for the project source) and [PyYAML](https://github.com/yaml/pyyaml/blob/main/LICENSE) (MIT). [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) is an optional numerical backend. Refer to each installed distribution for its full license notices, including licenses for bundled components.
