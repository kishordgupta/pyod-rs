//! Matched-input benchmark helper; see docs/BENCHMARKING.md.
use pyod_rs::*;
use std::{env, error::Error, fs, time::Instant};

fn read_csv(path: &str) -> std::result::Result<Vec<Vec<f64>>, Box<dyn Error>> {
    fs::read_to_string(path)?
        .lines()
        .filter(|s| !s.trim().is_empty())
        .map(|line| {
            line.split(',')
                .map(|v| v.trim().parse::<f64>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(Into::into)
        })
        .collect()
}

fn detector(name: &str) -> std::result::Result<Box<dyn Detector>, Box<dyn Error>> {
    Ok(match name {
        "ABOD" => Box::new(Abod::default()),
        "COPOD" => Box::new(Copod::default()),
        "ECOD" => Box::new(Ecod::default()),
        "HBOS" => Box::new(Hbos::default()),
        "IForest" => Box::new(IForest::default()),
        "KNN" => Box::new(Knn::default()),
        "LOF" => Box::new(Lof::default()),
        "PCA" => Box::new(Pca::default()),
        _ => return Err(format!("unknown model: {name}").into()),
    })
}

fn main() -> std::result::Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 6 {
        return Err("usage: benchmark_csv MODEL train.csv test.csv repeats warmup".into());
    }
    let (train, test) = (read_csv(&args[2])?, read_csv(&args[3])?);
    let repeats: usize = args[4].parse()?;
    let warmup: usize = args[5].parse()?;
    if repeats == 0 {
        return Err("repeats must be positive".into());
    }
    for iteration in 0..(warmup + repeats) {
        let mut det = detector(&args[1])?;
        let start = Instant::now();
        det.fit(&train)?;
        let fit = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let scores = det.decision_function(&test)?;
        let score = start.elapsed().as_secs_f64();
        if !scores.iter().all(|s| s.is_finite()) {
            return Err("non-finite scores".into());
        }
        if iteration >= warmup {
            let values: Vec<_> = scores.iter().map(|s| format!("{s:.17e}")).collect();
            println!(
                "{{\"fit_seconds\":{fit:.17e},\"score_seconds\":{score:.17e},\"scores\":[{}]}}",
                values.join(",")
            );
        }
    }
    Ok(())
}
