# Using pyod-rs

`pyod-rs` provides native Rust detectors with a PyOD-like interface. The default build has no runtime dependencies; the optional `deep` feature adds burn 0.22 and CPU neural detectors.

## Install and run

Add the crate to your application's `Cargo.toml`:

```toml
[dependencies]
pyod-rs = "0.1"
# With the neural detectors:
# pyod-rs = { version = "0.1", features = ["deep"] }
```

The crate import is `pyod_rs` (underscore). Keep `Cargo.lock` for reproducible application builds, and build performance-sensitive applications with `--release`.

To run the examples and tests, clone the repository:

```bash
git clone https://github.com/kishordgupta/pyod-rs.git
cd pyod-rs
cargo run --release --example quickstart
cargo test --release
# Neural implementations and their separate tests:
cargo test --release --features deep
```

To use unreleased changes, depend on the repository with `pyod-rs = { git = "https://github.com/kishordgupta/pyod-rs.git" }` and pin a commit with Cargo's `rev` option, or use `pyod-rs = { path = "../pyod-rs" }` for an adjacent local checkout.

## Fit and score

[examples/quickstart.rs](https://github.com/kishordgupta/pyod-rs/blob/main/examples/quickstart.rs) is a complete runnable program:

```rust
use pyod_rs::{Detector, Ecod, ProbaMethod, Result};

fn main() -> Result<()> {
    let train = vec![vec![0.0, 0.0], vec![0.1, 0.2], vec![-0.2, 0.1],
                     vec![0.2, -0.1], vec![-0.1, -0.2], vec![0.05, 0.08],
                     vec![-0.05, 0.03], vec![3.0, 3.0]];
    let test = vec![vec![0.02, 0.04], vec![7.0, -7.0], vec![0.1, -0.15]];
    let mut detector = Ecod::new(0.1);
    detector.fit(&train)?;
    let scores = detector.decision_function(&test)?;
    let labels = detector.predict(&test)?;
    let mapped = detector.predict_proba(&test, ProbaMethod::Linear)?;
    println!("threshold={}, scores={scores:?}, labels={labels:?}, mapped={mapped:?}",
             detector.threshold()?);
    Ok(())
}
```

Import the `Detector` trait to call its methods. Data is `&[Vec<f64>]`; results use `Result`/`OdError` for validation and unsupported operations. Provide finite values explicitly: the Rust matrix shape checks do not constitute a complete missing-value preprocessing pipeline.

| Method | Returns |
|---|---|
| `fit(&train)` | Fits detector and stores training state |
| `decision_scores()` / `labels()` / `threshold()` | Borrowed training scores / labels, and scalar threshold |
| `decision_function(&test)` | `Vec<f64>` raw scores, length = test rows |
| `predict(&test)` | `Vec<u8>` threshold labels |
| `predict_proba(&test, ProbaMethod::Linear or Unify)` | One mapped outlier score per row, unlike PyOD's two probability columns |
| `predict_confidence(&test)` | One confidence value per prediction |
| `fit_predict(&train)` | Fits and returns training labels |

Calling fit-dependent methods before fitting returns an error. Supervised models expose `fit_supervised(&x, &y)`; use `models::graph::GraphDetector::fit_graph` for graph detectors. Model-specific structs expose parameters: e.g. `Knn::new(10, KnnMethod::Largest, 0.1)` or `IForest::new(100, 0.1, 42)`.

For a custom threshold:

```rust
use pyod_rs::apply_thresholder;
// After fitting `detector`, select a threshold validated for your application.
let (threshold, training_labels) = apply_thresholder(&detector, &|_: &[f64]| 5.0)?;
let test_labels: Vec<u8> = detector.decision_function(&test)?
    .iter().map(|&score| u8::from(score > threshold)).collect();
```

`apply_thresholder` returns a threshold and labels; it does not update the detector's stored state. A subsequent `predict` still uses the original fitted threshold. The value 5.0 above is only an API illustration.

## Data and preparation

Use a nonempty, rectangular matrix of finite numeric features. Rows are observations; columns must have the same meaning and order in training and scoring data. Encode categorical fields deliberately, handle missing values, and exclude identifiers that merely encode row order. Check feature units before using distance-based methods.

Fit imputers, encoders and external scalers on training data and reuse those fitted transformations on validation and test data. Do not standardize the test set independently. Some detectors, including PCA and neural models, already have their own normalization options; inspect the model settings before adding another scaler. In C, `pyod_standardize` is an in-place convenience function that does not expose fitted training statistics for reuse on a separate test matrix.

Keep labels out of an unsupervised feature matrix. Evaluate on held-out labels when available. Split time series chronologically and avoid leaking future timestamps into preprocessing.

## Reading the outputs

| Output | Meaning | Interpretation |
|---|---|---|
| Training decision scores | Scores computed during fitting | Read the stored training attribute rather than assuming a later scoring call is identical. |
| New decision scores | Raw anomaly scores; larger generally means more unusual under the detector | Score units and ranges are model-specific. Do not compare an ECOD score directly with an HBOS or PCA score. |
| Threshold | Usually the `(1 - contamination)` training-score quantile | A label is 1 when its score is strictly greater than the threshold; ties can reduce the flagged fraction. MAD uses a fixed threshold. |
| Labels | 0 = inlier, 1 = outlier | These are decisions under the chosen threshold, not confirmed faults. Test data need not have the training contamination fraction. |
| Linear probability mapping | Training min-max scaling, clipped to [0, 1] | A value of 1 can mean only that a score reaches or exceeds the training maximum. It is not a calibrated probability of a real anomaly. |
| Unify probability mapping | Gaussian/erf score transformation using training score statistics | Also a score transformation; verify calibration on labeled data before treating it as a probability. |
| Prediction confidence | Rank/binomial-based confidence associated with a threshold decision | This is separate from the probability mapping. Small samples, ties, drift and violated assumptions limit its usefulness. |

`contamination=0.1` supplies an expected training outlier fraction for thresholding. It does not teach the model the true prevalence or imply every future batch contains 10% anomalies. These ports generally require contamination in `(0, 0.5]`. With normal-only training, choose and validate a threshold using held-out normal data and an acceptable false-alarm rate; an arbitrary positive contamination can manufacture training alerts.

The quick-start uses only eight training rows to expose the API. Its confidence output is especially coarse: `floor(n * contamination)` is zero, so the confidence calculation can return zero for a flagged sample. Use a representative, substantially larger training set for evaluation.

### Batches can affect scores

ECOD and COPOD concatenate stored training data with the incoming scoring batch when estimating empirical distributions. The same row can therefore receive a different score when scored alone, in another batch, or with duplicate rows. This also affects thresholded labels, mapped probabilities and confidence. Keep batch construction consistent between validation and deployment.

COF, SOD, SOS, LOCI, LMDD and Spectral Residual score the incoming batch using its own structure. R-Graph combines incoming and training rows. Matrix Profile and graph models are transductive and should be used through their fitted-data interfaces. Do not assume every detector supports independent scoring of a single unseen record.

### Accuracy and compatibility are separate checks

For deterministic models, compare training and test scores within a stated numerical tolerance, then check thresholds and labels, including ties. For randomized or neural models, compare AUC, average precision and task-specific operating points over multiple data splits and model seeds. Repeating a fixed seed measures timing variability, not seed sensitivity. The same seed number across libraries does not guarantee the same random stream.

ROC AUC measures ranking across thresholds, while average precision summarizes the precision-recall curve and depends on class prevalence. Neither measures accuracy at the selected threshold. For an alerting system, also measure precision, recall, false positives per day and detection delay at the chosen threshold.

The ports document deliberate differences for IForest, GAAL, AnoGAN, DevNet, ALAD, LSCP, VAE and degenerate PCA cases. In particular, the IForest score convention has a constant offset relative to PyOD for an otherwise identical forest; independently trained forests also differ through randomness. Matching AUC alone does not establish identical scores, calibrated probabilities or deployment performance. See [Models and PyOD parity](MODELS.md) for the model-specific differences.

## Choosing a method and interface

Start with a simple baseline such as ECOD, COPOD or HBOS, then evaluate alternatives on representative data. Use KNN/LOF when neighborhood structure is appropriate, accounting for the brute-force neighbor search in the ports. Use IForest when its sampling and tree assumptions fit the problem. Choose neural models for demonstrated validation benefit and budget for their training and backend costs.

Time-series methods expect one row per timestamp and one column per channel. Graph methods use a separate graph interface and score the fitted graph. Embedding methods require a user-supplied encoder; pretrained text/image encoders and audio file decoding are not bundled. DevNet and XGBOD require labels through their supervised fitting methods.

Large neighbor workloads and dense graph adjacency can consume substantial time or memory. The reported benchmark uses 10 features and at most 20,000 training rows; it does not establish million-row or sparse-graph scalability.

## CSV utilities and performance tests

The CSV scorers accept numeric, comma-separated rows without a header or label column. For example:

```bash
cargo run --release --example score_csv -- train.csv test.csv
cargo run --release --example compare
```

`score_csv` prints `model|training_scores|test_scores|training_labels|threshold` for its built-in model list. The `deep_score_csv`, `ts_score_csv` and `graph_score_csv` examples have their own model/data interfaces; inspect each source before invoking them.

The `compare` example is a native demonstration on synthetic data, not the full three-library README benchmark. Follow [BENCHMARKING.md](BENCHMARKING.md) for shared data, timed regions, versions and result interpretation. Rust neural tensors use f32 internally even though the public matrix uses f64; C neural code uses double precision. Backend and precision differences matter when comparing neural timing or score tolerances.
