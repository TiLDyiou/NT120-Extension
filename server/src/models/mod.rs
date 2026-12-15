pub mod bamibert;
pub mod fasttext;
pub mod oov_worker;
pub mod tfidf;

use anyhow::Result;
use ort::environment::Environment;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

pub fn ort_err<T, R>(res: std::result::Result<T, ort::Error<R>>) -> Result<T> {
    res.map_err(|e| anyhow::anyhow!("{e}"))
}

pub fn shared_ort_env() -> Result<Environment> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("nt120")
        .with_telemetry(false)
        .build()
        .map_err(|e| anyhow::anyhow!("Failed initializing ONNX Runtime environment: {e}"))?;
    let _ = ENV.set(env.clone());
    Ok(ENV.get().cloned().unwrap_or(env))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Tfidf,
    Fasttext,
    Bamibert,
}

impl ModelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelKind::Tfidf => "tfidf",
            ModelKind::Fasttext => "fasttext",
            ModelKind::Bamibert => "bamibert",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifyItem {
    pub sentiment: i8,
    pub toxicity: u8,
    pub sentiment_proba: [f32; 3],
    pub toxicity_proba: [f32; 4],
}

pub fn now_epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn softmax_with_temp(logits: &[f32], temp: f64) -> Vec<f64> {
    let inv_t = 1.0 / temp;
    let scaled: Vec<f64> = logits.iter().map(|&x| (x as f64) * inv_t).collect();
    let max_v = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = scaled.iter().map(|&x| (x - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum > 0.0 {
        for v in &mut exps {
            *v /= sum;
        }
    }
    exps
}
