#pragma once
#include "tinytransformer/matrix.hpp"

namespace tt {

Matrix relu(const Matrix& X);
Matrix layer_norm(const Matrix& X);
// linear -> ReLU -> linear. The add & norm step belongs to the block, not here.
Matrix feedforward(const Matrix& X, const Matrix& W1, const Matrix& W2);

}  // namespace tt
