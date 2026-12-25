#pragma once
#include "matrix.hpp"

Matrix softmax(const Matrix& A);
// softmax(Q K^T / sqrt(d_k)) V. With causal = true, a token cannot see later tokens.
Matrix attention(const Matrix& Q, const Matrix& K, const Matrix& V, bool causal = false);