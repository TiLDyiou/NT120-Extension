use anyhow::{bail, Context, Result};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct Config {
    pub bind_addr: String,
    pub api_key: String,
    pub tfidf_dir: PathBuf,
    pub fasttext_dir: PathBuf,
    pub bamibert_dir: PathBuf,
    pub bamibert_model_file: String,
    pub bamibert_enabled: bool,
    pub bamibert_idle_secs: u64,
    pub bamibert_max_batch: usize,
    pub bamibert_threads: usize,
    pub fasttext_threads: usize,
    pub fasttext_bin_path: Option<PathBuf>,
    pub fasttext_idx_path: Option<PathBuf>,
    pub oov_data_dir: PathBuf,
    pub oov_idle_secs: u64,
    pub oov_min_freq: u32,
    pub oov_max_learned: usize,
    pub max_texts_per_request: usize,
    pub cache_capacity: u64,
    pub relay_url: Option<String>,
    pub relay_secret: Option<String>,
    pub relay_proxy: Option<String>,
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn env_parse<T: std::str::FromStr>(name: &str, default: T) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => v
            .trim()
            .parse::<T>()
            .map_err(|e| anyhow::anyhow!("Invalid env {name}={v:?}: {e}")),
        _ => Ok(default),
    }
}

fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"),
        Err(_) => default,
    }
}

fn env_opt_str(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn env_opt_path(name: &str) -> Option<PathBuf> {
    env_opt_str(name).map(PathBuf::from)
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("API_KEY")
            .context("API_KEY environment variable is required")?
            .trim()
            .to_string();
        if api_key.is_empty() {
            bail!("API_KEY environment variable must not be empty");
        }

        let fasttext_bin_path = env_opt_path("FASTTEXT_BIN_PATH")
            .filter(|p| p.exists());
        let fasttext_idx_path = env_opt_path("FASTTEXT_IDX_PATH")
            .filter(|p| p.exists());

        let relay_url = env_opt_str("RELAY_URL");
        let relay_secret = env_opt_str("RELAY_SECRET");
        if relay_url.is_some() && relay_secret.is_none() {
            bail!("RELAY_SECRET environment variable is required when RELAY_URL is set");
        }
        let relay_proxy = env_opt_str("RELAY_PROXY")
            .or_else(|| env_opt_str("HTTPS_PROXY"))
            .or_else(|| env_opt_str("https_proxy"))
            .or_else(|| env_opt_str("HTTP_PROXY"))
            .or_else(|| env_opt_str("http_proxy"));

        Ok(Self {
            bind_addr: env_or("BIND_ADDR", "0.0.0.0:8080"),
            api_key,
            tfidf_dir: PathBuf::from(env_or("TFIDF_DIR", "../artifacts_runtime/tfidf")),
            fasttext_dir: PathBuf::from(env_or("FASTTEXT_DIR", "../artifacts_runtime/fasttext")),
            bamibert_dir: PathBuf::from(env_or("BAMIBERT_DIR", "../models/exported_model_bamibert")),
            bamibert_model_file: env_or("BAMIBERT_MODEL_FILE", "model.onnx"),
            bamibert_enabled: env_bool("BAMIBERT_ENABLED", true),
            bamibert_idle_secs: env_parse("BAMIBERT_IDLE_SECS", 600)?,
            bamibert_max_batch: env_parse("BAMIBERT_MAX_BATCH", 4)?.max(1),
            bamibert_threads: env_parse("BAMIBERT_THREADS", 2)?.max(1),
            fasttext_threads: env_parse("FASTTEXT_THREADS", 2)?.max(1),
            fasttext_bin_path,
            fasttext_idx_path,
            oov_data_dir: PathBuf::from(env_or("OOV_DATA_DIR", "./data/oov")),
            oov_idle_secs: env_parse("OOV_IDLE_SECS", 300)?,
            oov_min_freq: env_parse("OOV_MIN_FREQ", 2)?.max(1),
            oov_max_learned: env_parse("OOV_MAX_LEARNED", 50_000)?,
            max_texts_per_request: env_parse("MAX_TEXTS_PER_REQUEST", 32)?.max(1),
            cache_capacity: env_parse("CACHE_CAPACITY", 10_000)?,
            relay_url,
            relay_secret,
            relay_proxy,
        })
    }
}
