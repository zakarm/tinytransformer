#include "tinytransformer/matrix.hpp"
#include <iostream>
#include <cstdio>
#include <stdexcept>

namespace tt {

// Throws unless M is a non-empty rectangle.
static void check_matrix(const Matrix& M, const char* op) {
    if (M.empty() || M[0].empty())
        throw std::invalid_argument(std::string(op) + ": empty matrix");
    for (const auto& row : M)
        if (row.size() != M[0].size())
            throw std::invalid_argument(std::string(op) + ": rows have different lengths");
}

Matrix transpose(const Matrix& A) {
    check_matrix(A, "transpose");
    std::vector<std::vector<double>> result(A[0].size(), std::vector<double>(A.size()));
    for (size_t i = 0; i < A.size(); i++) {
        for (size_t j = 0; j < A[i].size(); j++) {
            result[j][i] = A[i][j];
        }
    }
    return result;
}

Matrix matmul(const Matrix& A, const Matrix& B) {
    check_matrix(A, "matmul");
    check_matrix(B, "matmul");
    if (A[0].size() != B.size())
        throw std::invalid_argument("matmul: columns of A must equal rows of B");

    size_t rows  = A.size();
    size_t cols  = B[0].size();
    size_t inner = B.size();

    Matrix result(rows, std::vector<double>(cols, 0.0));

    for (size_t i = 0; i < rows; i++){
        for (size_t k = 0; k < inner; k++){
            for (size_t j = 0; j < cols; j++){
                result[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return result;
}

Matrix scale(const Matrix& A, double s)
{
    check_matrix(A, "scale");
    std::vector<std::vector<double>> result(A.size(), std::vector<double>(A[0].size()));
    for (size_t i = 0; i < A.size(); i++){
        for (size_t j = 0; j < A[i].size(); j++){
            result[i][j] = A[i][j] * s;
        }
    }
    return result;
}

Matrix add(const Matrix& A, const Matrix& B) {
    check_matrix(A, "add");
    check_matrix(B, "add");
    if (A.size() != B.size() || A[0].size() != B[0].size())
        throw std::invalid_argument("add: shapes differ");

    Matrix result = A;
    for (size_t i = 0; i < A.size(); i++)
        for (size_t j = 0; j < A[i].size(); j++)
            result[i][j] += B[i][j];
    return result;
}

void print_matrix(const std::string& name, const Matrix& M) {
    std::cout << name << ":\n";
    for (auto& row : M) {
        for (double v : row) printf("%7.3f ", v);
        std::cout << "\n";
    }
    std::cout << "\n";
}

}  // namespace tt
