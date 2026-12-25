// A small test program without a test framework. Exit code 0 means every check passed.
#include "tinytransformer/transformer.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace tt;

static int failures = 0;

static void check(bool ok, const std::string& name) {
    std::cout << (ok ? "ok    " : "FAIL  ") << name << "\n";
    if (!ok) failures++;
}

static bool close(const Matrix& A, const Matrix& B, double tolerance = 1e-9) {
    if (A.size() != B.size()) return false;
    for (size_t i = 0; i < A.size(); i++) {
        if (A[i].size() != B[i].size()) return false;
        for (size_t j = 0; j < A[i].size(); j++)
            if (!(std::abs(A[i][j] - B[i][j]) <= tolerance)) return false;
    }
    return true;
}

template <typename Error, typename F>
static bool throws(F f) {
    try { f(); } catch (const Error&) { return true; }
    return false;
}

// Same formula as matrix() in reference.py.
static Matrix fixed_matrix(int rows, int cols, int seed) {
    Matrix M(rows, std::vector<double>(cols));
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) M[i][j] = ((i * 7 + j * 3 + seed * 5) % 11 - 5) / 5.0;
    return M;
}

static void test_matrix() {
    Matrix A = {{1, 2, 3}, {4, 5, 6}};
    check(close(transpose(A), {{1, 4}, {2, 5}, {3, 6}}), "transpose");
    check(close(matmul(A, transpose(A)), {{14, 32}, {32, 77}}), "matmul");
    check(close(add(A, scale(A, -1)), {{0, 0, 0}, {0, 0, 0}}), "add and scale");
    check(throws<std::invalid_argument>([&] { matmul(A, A); }), "matmul rejects wrong shapes");
    check(throws<std::invalid_argument>([&] { add(A, transpose(A)); }), "add rejects wrong shapes");
    check(throws<std::invalid_argument>([&] { transpose({}); }), "transpose rejects an empty matrix");
}

static void test_layers() {
    Matrix P = softmax({{1000, 1000}, {0, std::log(3.0)}});
    check(close(P, {{0.5, 0.5}, {0.25, 0.75}}), "softmax, also with large numbers");
    check(close(relu({{-1, 0, 2}}), {{0, 0, 2}}), "relu");
    check(close(layer_norm({{1, 3}}), {{-1, 1}}, 1e-5), "layer norm");
    check(close(feedforward({{1, -1}}, {{1, 0}, {0, 1}}, {{2, 3}, {4, 5}}), {{2, 3}}), "feed-forward");
}

static void test_positional_encoding() {
    Matrix PE = positional_encoding(6, 8);
    check(close({PE[0]}, {{0, 1, 0, 1, 0, 1, 0, 1}}), "positional encoding, first position");
    check(close(positional_encoding(2, 8, 4), {PE[4], PE[5]}), "positional encoding with an offset");
    check(positional_encoding(2, 5)[1][4] != 0.0, "positional encoding with an odd size");
}

static void test_attention() {
    Matrix X = fixed_matrix(4, 6, 1);
    MultiHeadAttention mha(3, 6);
    check(close(mha.concat_heads(mha.split_heads(X)), X), "split and concat heads");
    check(throws<std::invalid_argument>([] { MultiHeadAttention(3, 8); }), "d_model must divide by heads");
    check(throws<std::invalid_argument>([&] { attention(X, {X[0]}, {X[0]}, true); }), "causal needs enough keys");

    Matrix changed = X;
    changed[3] = {9, -9, 9, -9, 9, -9};
    Matrix before = mha.forward(X, X, X, true), after = mha.forward(changed, changed, changed, true);
    before.pop_back();
    after.pop_back();
    check(close(before, after), "a causal token does not see later tokens");
}

static void test_block_matches_numpy() {
    TransformerBlock block(2, 4, 6);
    block.mha.W_q = fixed_matrix(4, 4, 1);
    block.mha.W_k = fixed_matrix(4, 4, 2);
    block.mha.W_v = fixed_matrix(4, 4, 3);
    block.mha.W_o = fixed_matrix(4, 4, 4);
    block.W1 = fixed_matrix(4, 6, 5);
    block.W2 = fixed_matrix(6, 4, 6);

    // Printed by tests/reference.py
    Matrix expected = {
        {-1.407636080837, -0.136222846533, 0.136222846533, 1.407636080837},
        {-0.198521900873, 0.711993546134, -1.545499165482, 1.032027520221},
        {-0.215797371859, -0.464926104063, 1.664291210207, -0.983567734285},
    };
    check(close(block.forward(fixed_matrix(3, 4, 0)), expected), "block gives the same numbers as NumPy");
}

static void test_model() {
    Transformer model({20, 12, 3, 2, 24}, 7);
    std::vector<int> tokens = {3, 1, 4, 1, 5, 9};
    Matrix full = model.forward(tokens);
    check(full.size() == 6 && full[0].size() == 20, "one row of logits per token");

    std::vector<KVCache> caches(2);
    Matrix cached = model.forward_cached({3, 1, 4}, caches);  // three tokens together, then one by one
    for (int token : {1, 5, 9}) cached.push_back(model.forward_cached({token}, caches)[0]);
    check(close(cached, full), "KV cache gives the same logits as the full pass");
    check(caches[1].size() == 6, "cache counts its tokens");
    caches[1].clear();
    check(caches[1].size() == 0, "cache clears");

    auto text = model.generate(tokens, 10);
    check(text.size() == 16 && std::equal(tokens.begin(), tokens.end(), text.begin()), "generate keeps the prompt");
    check(text == model.generate(tokens, 10, false), "generate is the same with and without the cache");
    check(close(Transformer({20, 12, 3, 2, 24}, 7).forward(tokens), full), "the same seed gives the same model");
    check(throws<std::out_of_range>([&] { model.forward({20}); }), "unknown token ids are rejected");
    check(throws<std::invalid_argument>([&] { model.forward({}); }), "an empty prompt is rejected");
}

int main() {
    test_matrix();
    test_layers();
    test_positional_encoding();
    test_attention();
    test_block_matches_numpy();
    test_model();
    std::cout << (failures ? "\nFAILED: " + std::to_string(failures) : std::string("\nAll checks passed")) << "\n";
    return failures ? 1 : 0;
}
