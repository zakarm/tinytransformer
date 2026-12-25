#pragma once
#include "tinytransformer/matrix.hpp"

namespace tt {

struct KVCache {
    std::vector<Matrix> keys;
    std::vector<Matrix> values;

    void update(const Matrix& K, const Matrix& V);
    Matrix get_keys()   const;
    Matrix get_values() const;
    size_t size() const;  // number of cached tokens
    void clear();
};

}  // namespace tt
