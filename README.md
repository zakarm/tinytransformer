![Apollume tinytransformer. A transformer written from scratch in C++17, to learn how each part works. Created by Zakariae Mrabet.](.github/images/banner.png)

# tinytransformer

[![tests](https://github.com/Apollume-Labs/tinytransformer/actions/workflows/tests.yml/badge.svg)](https://github.com/Apollume-Labs/tinytransformer/actions/workflows/tests.yml)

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

On Windows, use CMake: `cmake -S . -B build`, `cmake --build build`, then `ctest --test-dir build -C Debug`.

## Use it in your code

```cpp
#include <tinytransformer/transformer.hpp>

// vocab_size, d_model, num_heads, num_layers, d_ff
tt::Transformer model({32, 16, 4, 2, 32}, /*seed=*/0);

tt::Matrix logits = model.forward({1, 2, 3});              // one row of 32 scores per token
std::vector<int> ids = model.generate({1, 2, 3}, 8);   // 8 new tokens, with the KV cache
```

With CMake, add it to your `CMakeLists.txt`:

```cmake
include(FetchContent)
FetchContent_Declare(tinytransformer
  GIT_REPOSITORY https://github.com/Apollume-Labs/tinytransformer
  GIT_TAG main)
FetchContent_MakeAvailable(tinytransformer)

target_link_libraries(your_program PRIVATE tinytransformer::tinytransformer)
```

Without CMake, compile with `-std=c++17 -I include` and link `libtinytransformer.a`.

Wrong shapes and unknown token ids raise `std::invalid_argument` or `std::out_of_range`.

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
std::vector<tt::KVCache> caches(model.blocks.size());        // one per layer
tt::Matrix a = model.forward_cached({1, 2, 3}, caches);      // the prompt
tt::Matrix b = model.forward_cached({4}, caches);            // only the new token
```

The tests check that this gives the same logits as running all the tokens together.

## How it is tested

`make test` checks every part, and compares one complete block with numbers from a separate NumPy version ([`tests/reference.py`](tests/reference.py)). The tests run on Linux, Windows and macOS.

## Limits

This is a project to learn from. The code is tested, but it is not made to run large models for real users.

- No training, no tokenizer and no loading of weights.
- Linear layers have no bias, and layer norm has no learned scale or shift.
- `Matrix` is a `std::vector` of rows of `double`. This is easy to read, but slow for large models.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch and commit rules, and for good first contributions. Report security problems as described in [SECURITY.md](SECURITY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Reference

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017

## About

An open source project by [Apollume](https://apollume.com), an AI engineering studio. Created by [Zakariae Mrabet](https://github.com/zakarm).

More from Apollume: [CGLib](https://github.com/Apollume-Labs/CGLib), camera calibration and measuring on a flat surface, in Python.

## License

[MIT](LICENSE)
