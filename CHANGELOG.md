# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the
version is `0.x`, a minor release may contain breaking changes; they are
called out under **Changed** or **Removed**.

## [Unreleased]

## [0.1.0] - 2026-12-15

First release.

### Added

- `Detector` trait mirroring PyOD's `BaseDetector`: `fit`, `decision_function`,
  `predict`, `fit_predict`, `predict_proba`, `predict_confidence`, and the
  fitted `decision_scores`, `threshold` and `labels`.
- Classical detectors with no dependencies: ABOD, CBLOF, CD, COF, COPOD, ECOD,
  GMM, HBOS, HDBSCAN, IForest, INNE, KDE, KNN, KPCA, LMDD, LOCI, LODA, LOF, MAD,
  MCD, OCSVM, PCA, QMCD, R-Graph, ROD, Sampling, SOD and SOS.
- Ensembles and combination: FeatureBagging, LSCP, SUOD, XGBOD, and the
  `combination` functions.
- Time-series detectors: Spectral Residual, Matrix Profile, k-Shape, SAND and
  the `TimeSeriesOD` wrapper.
- Non-neural graph detectors (SCAN, ANOMALOUS, Radar) and the generic
  `EmbeddingOD` / `MultiModalOD` with a user-supplied `Encoder<T>`.
- `deep` feature, built on burn 0.22: AutoEncoder, VAE, DeepSVDD, AE1SVM,
  LUNAR, DIF, ALAD, SO-GAAL, MO-GAAL, AnoGAN, DevNet, AudioAE, LSTM-AD, Anomaly
  Transformer, and the graph models DOMINANT, AnomalyDAE, CoLA, CONAD and GUIDE.
- Usage and benchmarking guides, runnable examples, and a shared-input
  benchmark script for comparing against PyOD.
- Documentation site at <https://kishordgupta.github.io/pyod-rs/>: the guide
  as an mdBook, with the rustdoc API reference under `/api/`.

[Unreleased]: https://github.com/kishordgupta/pyod-rs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kishordgupta/pyod-rs/releases/tag/v0.1.0
