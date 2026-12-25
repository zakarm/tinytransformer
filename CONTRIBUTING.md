# Contributing

Bug reports, questions and pull requests are welcome. By taking part, you agree to the [code of conduct](CODE_OF_CONDUCT.md).

For a new feature or a large change, open an issue first, so we can agree on it before you write code.

## Set up

```bash
git clone https://github.com/Apollume-Labs/tinytransformer
cd tinytransformer
make test
```

## Branches

`main` is the only permanent branch. It must always work, and nobody pushes to it directly.

1. Start a short branch from the newest `main`.
2. Name it `type/short-description`, with one of the types below. Example: `fix/empty-image`.
3. Open a pull request into `main`. Keep it to one subject.
4. The automatic tests must pass and a maintainer must approve it.
5. A maintainer merges it with "Squash and merge". The branch can then be deleted.

## Commit and pull request titles

Titles follow [Conventional Commits](https://www.conventionalcommits.org): `type: what changes`. The pull request title becomes the commit on `main`.

| Type | Use it for |
|---|---|
| `feat` | something new for users |
| `fix` | a bug |
| `docs` | documentation only |
| `test` | tests only |
| `refactor` | code that changes without a change for users |
| `perf` | faster code |
| `ci`, `chore` | automation, tools and dependencies |

When a change breaks code that uses tinytransformer, add `!` after the type, such as `feat!: rename Plane`, and explain in the pull request what users must change.

## Code

1. Add a check in `tests/tests.cpp` for each change.
2. Use C++17 and the standard library only. No other dependencies.
3. Clear code comes before fast code: people read this project to learn.
4. When you add a formula, compare it with another source, as `tests/reference.py` does with NumPy.

Before you open the pull request, run `make test` and `make sanitize`, without compiler warnings.

When users will notice the change, add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).

## Versions and releases

Versions follow [Semantic Versioning](https://semver.org). Before 1.0.0, a new minor version (0.1 to 0.2) may break existing code.

For maintainers:

1. In a pull request, change `VERSION` in `CMakeLists.txt`, and move the "Unreleased" lines in the changelog under the new version.
2. After the merge, tag that commit: `git tag -a v0.2.0 -m "v0.2.0" && git push origin v0.2.0`.
3. The release workflow runs the tests and publishes the release on GitHub.

## Good first contributions

- Bias terms, and a learned scale and shift in layer norm
- Temperature and top-k sampling in `Transformer::generate`
- Saving and loading weights
- Backward pass and a training loop
