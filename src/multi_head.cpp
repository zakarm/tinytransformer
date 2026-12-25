#include "tinytransformer/multi_head.hpp"
#include <stdexcept>

namespace tt {

static Matrix identity(int n) {
    Matrix I(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; i++) I[i][i] = 1.0;
    return I;
}

MultiHeadAttention::MultiHeadAttention(int num_heads, int d_model) {
    if (num_heads <= 0 || d_model <= 0 || d_model % num_heads != 0)
        throw std::invalid_argument("MultiHeadAttention: d_model must be a positive multiple of num_heads");

    this->num_heads = num_heads;
    this->d_model = d_model;
    this->d_k = d_model / num_heads;
    this->W_q = this->W_k = this->W_v = this->W_o = identity(d_model);
}

std::vector<Matrix> MultiHeadAttention::split_heads(const Matrix& X) const {
    std::vector<Matrix> result;
    for (int h = 0; h < this->num_heads; h++) 
    {
        Matrix head;
        for (const auto& row : X) {
            std::vector<double> head_row(row.begin() + h * this->d_k, row.begin() + (h + 1) * this->d_k);
            head.push_back(head_row);
        }
        result.push_back(head);
    }
    return result;
}

Matrix MultiHeadAttention::concat_heads(const std::vector<Matrix>& heads) const {
    Matrix result;
    for (size_t i = 0; i < heads[0].size(); i++)
    {
        std::vector<double> row;
        for (const auto& head : heads) {
            row.insert(row.end(), head[i].begin(), head[i].end());
        }
        result.push_back(row);
    }
    return result;
}

Matrix MultiHeadAttention::attend(const Matrix& q, const Matrix& k, const Matrix& v, bool causal) const {
    std::vector<Matrix> Q_heads = split_heads(q);
    std::vector<Matrix> K_heads = split_heads(k);
    std::vector<Matrix> V_heads = split_heads(v);

    std::vector<Matrix> head_outputs;
    for (int h = 0; h < this->num_heads; h++) {
        head_outputs.push_back(attention(Q_heads[h], K_heads[h], V_heads[h], causal));
    }
    return matmul(concat_heads(head_outputs), this->W_o);
}

Matrix MultiHeadAttention::forward(const Matrix& Q, const Matrix& K, const Matrix& V, bool causal) const {
    return attend(matmul(Q, this->W_q), matmul(K, this->W_k), matmul(V, this->W_v), causal);
}

Matrix MultiHeadAttention::forward_cached(const Matrix& X, KVCache& cache) const {
    cache.update(matmul(X, this->W_k), matmul(X, this->W_v));
    return attend(matmul(X, this->W_q), cache.get_keys(), cache.get_values(), true);
}

}  // namespace tt
