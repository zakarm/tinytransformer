# Contributing

Bug reports, questions and pull requests are welcome.

1. For a bug, open an issue with your compiler, your system and the shortest code that shows it.
2. For a new feature, open an issue first, so we can agree on it before you write code.
3. Make a branch, change the code, and add a check in `tests/tests.cpp`.
4. Run `make test` and `make sanitize`. Both must pass, without compiler warnings.
5. Open the pull request and say what it changes and why.

## Rules for the code

- C++17 and the standard library only. No other dependencies.
- Clear code comes before fast code: people read this project to learn.
- When you add a formula, compare it with another source, as `tests/reference.py` does with NumPy.

## Good first contributions

- Bias terms and a learned scale and shift in layer norm
- Temperature and top-k sampling in `Transformer::generate`
- Saving and loading weights
- Backward pass and a training loop
