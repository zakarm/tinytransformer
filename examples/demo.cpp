#include "tinytransformer/transformer.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>

using namespace tt;

static Matrix identity(int n) {
    Matrix I(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; i++) I[i][i] = 1.0;
    return I;
}

static double max_difference(const std::vector<double>& a, const std::vector<double>& b) {
    double diff = 0.0;
    for (size_t i = 0; i < a.size(); i++) diff = std::max(diff, std::abs(a[i] - b[i]));
    return diff;
}

int main() {
    // =================================================================
    // Part 1 — one transformer block, all tokens at once
    //
    // "The cat sat down"  →  4 tokens, d_model=8, 2 heads
    // =================================================================

    const std::vector<std::string> words = {"The", "cat", "sat", "down"};
    const Matrix X = {
        {0.9, 0.1, 0.4, 0.8, 0.3, 0.6, 0.2, 0.7},  // "The"
        {0.5, 0.8, 0.2, 0.6, 0.9, 0.1, 0.7, 0.3},  // "cat"
        {0.3, 0.6, 0.9, 0.2, 0.7, 0.4, 0.8, 0.1},  // "sat"
        {0.7, 0.3, 0.6, 0.5, 0.1, 0.9, 0.4, 0.8},  // "down"
    };

    TransformerBlock block(2, 8, 8);
    block.W1 = block.W2 = identity(8);

    Matrix X_pe = add_positional_encoding(X);
    Matrix full = block.forward(X_pe);

    print_matrix("Input X  (4 tokens x d_model=8)", X);
    print_matrix("After positional encoding", X_pe);
    print_matrix("Transformer block output", full);

    // =================================================================
    // Part 2 — KV cache: the same tokens, one at a time
    // =================================================================

    std::cout << "KV cache, one token at a time:\n";
    KVCache cache;
    for (size_t t = 0; t < X.size(); t++) {
        Matrix output = block.forward_cached(add_positional_encoding({X[t]}, t), cache);
        std::cout << "  step " << t << "  \"" << words[t] << "\"  attends to " << cache.size()
                  << " token(s), largest difference from Part 1: "
                  << max_difference(output[0], full[t]) << "\n";
    }

    // =================================================================
    // Part 3 — a small complete model: token ids in, token ids out
    // =================================================================

    Transformer model({/*vocab_size=*/32, /*d_model=*/16, /*num_heads=*/4, /*num_layers=*/2, /*d_ff=*/32});
    std::cout << "\nGenerated token ids (random weights, no meaning):\n ";
    for (int token : model.generate({1, 2, 3}, 8)) std::cout << " " << token;
    std::cout << "\n";
    return 0;
}
