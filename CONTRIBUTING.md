# Contributing to pyod-rs

Bug reports, parity fixes, new detectors, documentation and benchmarks are all
welcome. By taking part you agree to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Before you start

- **Bugs and parity gaps:** open an issue with a small reproduction. If the
  result differs from PyOD, include the PyOD version, the data (or the code
  that generates it) and both outputs.
- **New detectors or API changes:** open an issue first so the design can be
  agreed before you write the code.
- **Security problems:** do not open a public issue. See
  [SECURITY.md](SECURITY.md).

## Development setup

You need a stable Rust toolchain at or above the version in `rust-version` in
[Cargo.toml](Cargo.toml). Nothing else is required for the default build.

```bash
git clone https://github.com/kishordgupta/pyod-rs.git
cd pyod-rs
cargo test --release
```

## Checks

CI runs the following on every pull request. Run them locally before pushing:

```bash
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --features deep -- -D warnings
cargo test --release
cargo test --release --features deep
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
```

If you change dependencies, also run `cargo deny check`
([cargo-deny](https://github.com/EmbarkStudios/cargo-deny)).

Tests run in release mode because the detector tests are numeric and slow
without optimisation.

## Guidelines

- **Dependencies.** The default build has no dependencies, and that is a
  feature. Code that needs a dependency belongs behind a Cargo feature, as the
  neural detectors do behind `deep`.
- **No `unsafe`.** The crate forbids `unsafe` code.
- **Parity with PyOD.** A port should follow the PyOD implementation it is
  based on, including parameter names and defaults. Deterministic detectors
  should match PyOD's scores; randomised ones should match in ROC AUC. Where
  the port differs on purpose, say so in the README section "Where the port
  deliberately differs".
- **Errors, not panics.** Invalid input and parameters return `OdError`.
- **Tests.** A new detector needs a test in `tests/detectors.rs` (or
  `tests/deep.rs`) covering fit, scoring new data, and the unfitted and
  bad-input error paths. A bug fix needs a test that fails without the fix.
- **Docs.** Public items need a doc comment. User-visible changes need an
  entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
- **Benchmarks.** Follow [docs/BENCHMARKING.md](docs/BENCHMARKING.md) before
  adding or changing a timing claim, and commit the raw measurements.

## Documentation site

The [documentation site](https://kishordgupta.github.io/pyod-rs/) is built from
`docs/` with [mdBook](https://rust-lang.github.io/mdBook/), plus the rustdoc API
reference, and is published by the `Docs site` workflow on every push to
`main`. To preview a change to the guide:

```bash
cargo install mdbook --locked
mdbook serve --open
```

Pages are listed in `docs/SUMMARY.md`. Keep links between pages relative, and
link to files outside `docs/` by their GitHub URL; the workflow fails on a
broken internal link. The "Models and PyOD parity" page is pulled from the
README sections marked with `ANCHOR` comments, so edit those in the README.

## Adding a detector

1. Add `src/models/<name>.rs` (or `src/deep/<name>.rs` for a neural model) and
   register the module in the matching `mod.rs`.
2. Implement `Detector`. Store the fitted state in a `FitState` so the shared
   `predict`, `predict_proba` and `predict_confidence` work unchanged.
3. Add tests, a row in the README model lists, and a changelog entry.

## Pull requests

- Keep each pull request to one logical change.
- Write commit subjects in the imperative mood ("Add LOF kd-tree search").
- Fill in the pull request template; link the issue it closes.

## Compatibility policy

- **Versioning:** [Semantic Versioning](https://semver.org). While the version
  is `0.x`, breaking changes bump the minor version.
- **Minimum supported Rust version (MSRV):** the `rust-version` in
  `Cargo.toml`, checked in CI. It is currently set by the optional burn
  dependency. Raising it is not treated as a breaking change, but is noted in
  the changelog.

## Licence

Contributions are accepted under the project's
[BSD 2-Clause licence](LICENSE).
