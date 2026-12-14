# Security Policy

## Supported versions

Security fixes are made on the latest released `0.x` version and on `main`.

## Reporting a vulnerability

Please do not report security problems in public issues or pull requests.

Use GitHub's private reporting instead: open the repository's
[Security tab](https://github.com/kishordgupta/pyod-rs/security/advisories/new)
and choose **Report a vulnerability**. Include:

- the affected version or commit,
- a description of the problem and its impact,
- a minimal reproduction if you have one.

You can expect an acknowledgement within 7 days. Once a fix is ready, a patched
release and a GitHub security advisory are published, with credit to the
reporter unless they prefer otherwise.

## Scope

pyod-rs is a numerical library. Problems in scope include memory exhaustion,
panics or non-termination that crafted input can trigger through the public
API, and vulnerable dependencies pulled in by the `deep` feature. The crate
forbids `unsafe` code, and its dependencies are checked against the
[RustSec advisory database](https://rustsec.org) on a weekly schedule.
