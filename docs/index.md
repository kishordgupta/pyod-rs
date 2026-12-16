# pyod-rs

pyod-rs is a Rust port of [PyOD](https://github.com/yzhao062/pyod), the Python
outlier detection library. It covers every detector in `pyod/models` behind one
`Detector` trait that mirrors PyOD's `BaseDetector`.

This is an independent, unofficial port and is not affiliated with or endorsed by
the PyOD project.

- **Default build:** no dependencies. Includes the classical, ensemble,
  time-series and non-neural graph detectors.
- **`deep` feature:** adds the neural-network detectors, built on
  [burn](https://burn.dev) 0.22 with a pure-Rust CPU backend.
- **No `unsafe` code**, and Rust 1.95 or newer.

## Install

```toml
[dependencies]
# Classical models:
pyod-rs = "0.1"
# With the neural models:
# pyod-rs = { version = "0.1", features = ["deep"] }
```

The crate is imported as `pyod_rs`.

## A first detector

```rust
use pyod_rs::{Detector, Ecod, ProbaMethod, Result};

fn main() -> Result<()> {
    // One row per sample. The last row is far from the rest.
    let mut train: Vec<Vec<f64>> = (0..50)
        .map(|i| vec![(i % 7) as f64, (i % 5) as f64])
        .collect();
    train.push(vec![40.0, -30.0]);
    let test = vec![vec![3.0, 2.0], vec![-25.0, 60.0]];

    let mut detector = Ecod::new(0.05); // expected outlier fraction
    detector.fit(&train)?;

    let train_labels = detector.labels()?; // 1 = outlier
    let scores = detector.decision_function(&test)?; // higher = more anomalous
    let labels = detector.predict(&test)?;
    let probabilities = detector.predict_proba(&test, ProbaMethod::Unify)?;
    let confidence = detector.predict_confidence(&test)?;

    println!("{train_labels:?} {scores:?} {labels:?} {probabilities:?} {confidence:?}");
    Ok(())
}
```

Every detector follows the same pattern: construct, `fit`, then score.

## Where to go next

| If you want to | Read |
|---|---|
| Install, prepare data and interpret scores, labels and probabilities | [Using pyod-rs](USAGE.md) |
| See which detectors exist and how closely each matches PyOD | [Models and PyOD parity](MODELS.md) |
| Look up a type, trait or function | [API reference](https://kishordgupta.github.io/pyod-rs/api/pyod_rs/) |
| Compare speed with PyOD and the C port | [Benchmarking](BENCHMARKING.md) |

## Project

- Source, issues and releases: [github.com/kishordgupta/pyod-rs](https://github.com/kishordgupta/pyod-rs)
- [Changelog](https://github.com/kishordgupta/pyod-rs/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/kishordgupta/pyod-rs/blob/main/CONTRIBUTING.md)
- [Security policy](https://github.com/kishordgupta/pyod-rs/blob/main/SECURITY.md)
- Licence: [BSD 2-Clause](https://github.com/kishordgupta/pyod-rs/blob/main/LICENSE), the same as PyOD

If you use pyod-rs in research, please cite it using
[CITATION.cff](https://github.com/kishordgupta/pyod-rs/blob/main/CITATION.cff),
together with the PyOD paper:

> Zhao, Y., Nasrullah, Z. and Li, Z., 2019. PyOD: A Python Toolbox for Scalable
> Outlier Detection. *Journal of Machine Learning Research*, 20(96), pp. 1–7.
