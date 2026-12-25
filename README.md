# tinytransformer

[![tests](https://github.com/zakarm/tinytransformer/actions/workflows/tests.yml/badge.svg)](https://github.com/zakarm/tinytransformer/actions/workflows/tests.yml)

A decoder-only transformer written from scratch in C++17, to learn how each part works. It uses only the standard library.

It covers matrix operations, causal multi-head attention, the feed-forward block, positional encoding, a KV cache, and a small complete model that takes token ids and generates new ones.

There is no training code yet. The model starts with random weights, so the text it generates has no meaning.

## Build and run

You need `make` and a C++17 compiler (`g++` or `clang++`).

```bash
make                # builds libtinytransformer.a and the demo
./tinytransformer   # runs the demo
make test           # runs the tests
make sanitize       # runs the tests with memory checks
make clean          # removes everything that was built
```

## Use it in your code

```cpp
#include "include/transformer.hpp"

// vocab_size, d_model, num_heads, num_layers, d_ff
Transformer model({32, 16, 4, 2, 32}, /*seed=*/0);

Matrix logits = model.forward({1, 2, 3});              // one row of 32 scores per token
std::vector<int> ids = model.generate({1, 2, 3}, 8);   // 8 new tokens, with the KV cache
```

Compile it with `-std=c++17 -I . -I include` and link `libtinytransformer.a`.

## Architecture

```
token ids
  ──► embedding x sqrt(d_model)
  ──► + positional encoding
  ──► N blocks:
        causal multi-head attention  ──► add & layer norm
        linear ──► ReLU ──► linear   ──► add & layer norm
  ──► x embedding^T
  ──► logits (one score per vocabulary entry)
```

| Part | File |
|---|---|
| Matrix multiply, transpose, scale, add | `src/matrix.cpp` |
| Softmax, attention, causal mask | `src/attention.cpp` |
| Multi-head attention with learned projections | `src/multi_head.cpp` |
| Feed-forward, ReLU, layer norm | `src/feedforward.cpp` |
| Sinusoidal positional encoding | `src/positional_encoding.cpp` |
| KV cache | `src/kv_cache.cpp` |
| Block, complete model, greedy generation | `src/transformer.cpp` |

## The KV cache

Without a cache, each new token means computing the keys and values of all earlier tokens again. The cache keeps them, so only the new token goes through the model:

```cpp
std::vector<KVCache> caches(model.blocks.size());        // one per layer
Matrix a = model.forward_cached({1, 2, 3}, caches);      // the prompt
Matrix b = model.forward_cached({4}, caches);            // only the new token
```

The tests check that this gives the same logits as running all the tokens together.

## How it is tested

`make test` checks every part, and compares one complete block with numbers from a separate NumPy version ([`tests/reference.py`](tests/reference.py)).

## Limits

- No training, no tokenizer and no loading of weights.
- Linear layers have no bias, and layer norm has no learned scale or shift.
- `Matrix` is a `std::vector` of rows of `double`. This is easy to read, but slow for large models.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), which also lists good first contributions.

## Reference

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017

## License

[MIT](LICENSE)
