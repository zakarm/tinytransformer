#include "tinytransformer/transformer.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace tt {

TransformerBlock::TransformerBlock(int num_heads, int d_model, int d_ff)
    : mha(num_heads, d_model),
      W1(d_model, std::vector<double>(d_ff, 0.0)),
      W2(d_ff, std::vector<double>(d_model, 0.0)) {}

Matrix TransformerBlock::forward(const Matrix& X, bool causal) const {
    Matrix h = layer_norm(add(X, mha.forward(X, X, X, causal)));
    return layer_norm(add(h, feedforward(h, W1, W2)));
}

Matrix TransformerBlock::forward_cached(const Matrix& X, KVCache& cache) const {
    Matrix h = layer_norm(add(X, mha.forward_cached(X, cache)));
    return layer_norm(add(h, feedforward(h, W1, W2)));
}

// Uniform values in [-limit, limit], limit = sqrt(3 / columns).
// std::uniform_real_distribution gives different numbers on different compilers,
// so the raw generator output is scaled by hand.
static Matrix random_matrix(int rows, int cols, std::mt19937& rng) {
    double limit = std::sqrt(3.0 / cols);
    Matrix M(rows, std::vector<double>(cols));
    for (auto& row : M)
        for (double& v : row) v = (rng() / 4294967295.0 * 2.0 - 1.0) * limit;
    return M;
}

Transformer::Transformer(const TransformerConfig& config, unsigned seed) : config(config) {
    if (config.vocab_size <= 0 || config.num_layers <= 0 || config.d_ff <= 0)
        throw std::invalid_argument("Transformer: all sizes must be positive");

    std::mt19937 rng(seed);
    for (int i = 0; i < config.num_layers; i++) {
        TransformerBlock block(config.num_heads, config.d_model, config.d_ff);
        for (Matrix* W : {&block.mha.W_q, &block.mha.W_k, &block.mha.W_v, &block.mha.W_o})
            *W = random_matrix(config.d_model, config.d_model, rng);
        block.W1 = random_matrix(config.d_model, config.d_ff, rng);
        block.W2 = random_matrix(config.d_ff, config.d_model, rng);
        this->blocks.push_back(block);
    }
    this->embedding = random_matrix(config.vocab_size, config.d_model, rng);
}

Matrix Transformer::embed(const std::vector<int>& tokens) const {
    if (tokens.empty()) throw std::invalid_argument("Transformer: no tokens");
    Matrix X;
    for (int token : tokens) {
        if (token < 0 || token >= config.vocab_size)
            throw std::out_of_range("Transformer: token id outside the vocabulary");
        X.push_back(embedding[token]);
    }
    return scale(X, std::sqrt(config.d_model));
}

Matrix Transformer::forward(const std::vector<int>& tokens) const {
    Matrix X = add_positional_encoding(embed(tokens));
    for (const auto& block : blocks) X = block.forward(X);
    return matmul(X, transpose(embedding));
}

Matrix Transformer::forward_cached(const std::vector<int>& tokens, std::vector<KVCache>& caches) const {
    if (caches.size() != blocks.size())
        throw std::invalid_argument("Transformer: one KVCache per layer is needed");

    Matrix X = add_positional_encoding(embed(tokens), caches[0].size());
    for (size_t i = 0; i < blocks.size(); i++) X = blocks[i].forward_cached(X, caches[i]);
    return matmul(X, transpose(embedding));
}

std::vector<int> Transformer::generate(std::vector<int> tokens, int max_new_tokens, bool use_cache) const {
    std::vector<KVCache> caches(blocks.size());
    std::vector<int> pending = tokens;

    for (int n = 0; n < max_new_tokens; n++) {
        Matrix logits = use_cache ? forward_cached(pending, caches) : forward(tokens);
        const auto& last = logits.back();
        int next = std::max_element(last.begin(), last.end()) - last.begin();
        tokens.push_back(next);
        pending = {next};
    }
    return tokens;
}

}  // namespace tt
