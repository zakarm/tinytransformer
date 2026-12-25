#pragma once
#include "tinytransformer/matrix.hpp"

namespace tt {

// Sinusoidal encoding. offset is the position of the first row, for decoding with a cache.
Matrix positional_encoding(int seq_len, int d_model, int offset = 0);
Matrix add_positional_encoding(const Matrix& X, int offset = 0);

}  // namespace tt
