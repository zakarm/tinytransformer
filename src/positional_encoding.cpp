#include "tinytransformer/positional_encoding.hpp"
#include <cmath>

namespace tt {

Matrix positional_encoding(int seq_len, int d_model, int offset) {
    Matrix PE(seq_len, std::vector<double>(d_model, 0.0));
    for (int row = 0; row < seq_len; row++) {
        int pos = offset + row;
        for (int i = 0; 2 * i < d_model; i++) {
            double denom = std::pow(10000.0, (2.0 * i) / d_model);
            PE[row][2*i] = std::sin(pos / denom);
            if (2 * i + 1 < d_model) PE[row][2*i+1] = std::cos(pos / denom);
        }
    }
    return PE;
}

Matrix add_positional_encoding(const Matrix& X, int offset) {
    return add(X, positional_encoding(X.size(), X[0].size(), offset));
}

}  // namespace tt
