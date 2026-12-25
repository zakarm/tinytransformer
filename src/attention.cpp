#include "tinytransformer/attention.hpp"
#include <cmath>
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tt {

Matrix softmax(const Matrix& A) {
    Matrix result = A;

    for (auto row = result.begin(); row != result.end(); ++row){
        double max = *std::max_element(row->begin(), row->end());
        std::transform(row->begin(), row->end(), row->begin(),
               [max](double c) { return c - max; });
        std::transform(row->begin(), row->end(), row->begin(),
               [](double c) { return std::exp(c); });
        double sum = std::accumulate(row->begin(), row->end(), 0.0);
        std::transform(row->begin(), row->end(), row->begin(),
               [sum](double c) { return c / sum; });
    }
    return result;
}

Matrix attention(const Matrix& Q, const Matrix& K, const Matrix& V, bool causal) {
    if (K.empty() || K.size() != V.size())
        throw std::invalid_argument("attention: K and V must have the same number of rows");
    if (causal && Q.size() > K.size())
        throw std::invalid_argument("attention: causal needs at least as many keys as queries");

    int d_k = K[0].size();

    Matrix scores = matmul(Q, transpose(K));
    Matrix scaled  = scale(scores, 1.0 / std::sqrt(d_k));

    if (causal) {
        // With a cache, Q holds only the newest tokens: row i of Q is token past + i.
        size_t past = K.size() - Q.size();
        for (size_t i = 0; i < scaled.size(); i++)
            for (size_t j = past + i + 1; j < scaled[i].size(); j++)
                scaled[i][j] = -std::numeric_limits<double>::infinity();
    }

    Matrix weights = softmax(scaled);
    return matmul(weights, V);
}

}  // namespace tt
