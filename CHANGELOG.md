# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## Unreleased

## 0.1.0

First release.

- Matrix operations, causal multi-head attention, feed-forward block, layer norm and positional encoding
- KV cache that gives the same result as the full pass
- `tt::Transformer`: embedding, blocks, logits and greedy generation, with random weights
- Everything is in the namespace `tt`, and headers are under `tinytransformer/`
- Builds with Make or CMake, and can be installed with CMake
