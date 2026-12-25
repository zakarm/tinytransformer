#pragma once
#include "tinytransformer/attention.hpp"
#include "tinytransformer/kv_cache.hpp"

namespace tt {

struct MultiHeadAttention {
    int num_heads;
    int d_model;
    int d_k;

    // Learned projections, d_model x d_model. They start as the identity.
    Matrix W_q, W_k, W_v, W_o;

    MultiHeadAttention(int num_heads, int d_model);

    std::vector<Matrix> split_heads(const Matrix& X) const;
    Matrix concat_heads(const std::vector<Matrix>& heads) const;
    Matrix forward(const Matrix& Q, const Matrix& K, const Matrix& V, bool causal = false) const;

    // Self-attention on new tokens only. Adds their K and V to the cache.
    Matrix forward_cached(const Matrix& X, KVCache& cache) const;

private:
    Matrix attend(const Matrix& q, const Matrix& k, const Matrix& v, bool causal) const;
};

}  // namespace tt
