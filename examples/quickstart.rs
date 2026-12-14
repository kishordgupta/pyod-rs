//! Complete ECOD example. Run: cargo run --release --example quickstart
use pyod_rs::{Detector, Ecod, ProbaMethod, Result};

fn main() -> Result<()> {
    // Rows are samples; columns are the same two numeric features in both sets.
    let train = vec![
        vec![0.0, 0.0],
        vec![0.1, 0.2],
        vec![-0.2, 0.1],
        vec![0.2, -0.1],
        vec![-0.1, -0.2],
        vec![0.05, 0.08],
        vec![-0.05, 0.03],
        vec![3.0, 3.0],
    ];
    let test = vec![vec![0.02, 0.04], vec![7.0, -7.0], vec![0.1, -0.15]];
    let mut detector = Ecod::new(0.1);
    detector.fit(&train)?;
    let scores = detector.decision_function(&test)?;
    let labels = detector.predict(&test)?;
    let scaled = detector.predict_proba(&test, ProbaMethod::Linear)?;
    let confidence = detector.predict_confidence(&test)?;
    println!("threshold: {:.6}", detector.threshold()?);
    for i in 0..test.len() {
        println!(
            "row {i}: score={:.6} label={} scaled_score={:.6} confidence={:.6}",
            scores[i], labels[i], scaled[i], confidence[i]
        );
    }
    // Scaled scores and confidence are not calibrated probabilities of a real fault.
    Ok(())
}
