#pragma once
#include <vector>
#include <string>

namespace tt {

using Matrix = std::vector<std::vector<double>>;

// All operations throw std::invalid_argument when the shapes do not fit.
Matrix matmul(const Matrix& A, const Matrix& B);
Matrix transpose(const Matrix& A);
Matrix scale(const Matrix& A, double s);
Matrix add(const Matrix& A, const Matrix& B);
void   print_matrix(const std::string& name, const Matrix& M);

}  // namespace tt
