"""Computes the expected numbers in tests.cpp with NumPy, separately from the C++ code.

Run: python tests/reference.py   (needs numpy; `make test` does not need Python)
"""
import numpy as np


def matrix(rows, cols, seed):
    """Simple fixed values between -1 and 1; tests.cpp has the same formula."""
    return np.array([[((i * 7 + j * 3 + seed * 5) % 11 - 5) / 5 for j in range(cols)] for i in range(rows)])


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def norm(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-6)


n, d, h, ff = 3, 4, 2, 6
x = matrix(n, d, 0)
wq, wk, wv, wo = (matrix(d, d, s) for s in (1, 2, 3, 4))
w1, w2 = matrix(d, ff, 5), matrix(ff, d, 6)

q, k, v = ((x @ w).reshape(n, h, d // h).transpose(1, 0, 2) for w in (wq, wk, wv))
scores = q @ k.transpose(0, 2, 1) / np.sqrt(d // h)
scores[:, np.triu(np.ones((n, n), bool), 1)] = -np.inf
attention = (softmax(scores) @ v).transpose(1, 0, 2).reshape(n, d) @ wo
hidden = norm(x + attention)
out = norm(hidden + np.maximum(hidden @ w1, 0) @ w2)

for row in out:
    print("{" + ", ".join(f"{value:.12f}" for value in row) + "},")
