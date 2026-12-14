## Summary

<!-- What does this change, and why? Link the issue it closes: "Closes #123". -->

## Checks

- [ ] `cargo fmt --all --check`
- [ ] `cargo clippy --all-targets -- -D warnings` (and with `--features deep` if neural code changed)
- [ ] `cargo test --release` (and with `--features deep` if neural code changed)
- [ ] Tests added or updated
- [ ] `CHANGELOG.md` updated under `[Unreleased]` for user-visible changes

## Parity with PyOD

<!-- For detector changes: which PyOD version did you compare against, and how
do the scores or ROC AUC compare? Write "n/a" otherwise. -->
