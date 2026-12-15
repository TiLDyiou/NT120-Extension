use anyhow::{bail, Context, Result};
use ndarray::Array2;
use ort::ep;
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use regex::Regex;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tokio::time::{interval, Duration};
use tracing::info;
use unicode_normalization::UnicodeNormalization;

use super::{now_epoch_secs, ort_err, ClassifyItem};

const MAX_LENGTH: usize = 256;
const PAD_ID: i64 = 1;

struct BamiBertPatterns {
    zero_width: Regex,
    html_tag: Regex,
    url: Regex,
    multi_space: Regex,
}

fn patterns() -> &'static BamiBertPatterns {
    static PATS: OnceLock<BamiBertPatterns> = OnceLock::new();
    PATS.get_or_init(|| BamiBertPatterns {
        zero_width: Regex::new(r"[\u{200B}\u{200C}\u{200D}\u{200E}\u{200F}\u{FEFF}]").unwrap(),
        html_tag: Regex::new(r"<[^>]+>").unwrap(),
        url: Regex::new(r"https?://\S+|www\.\S+").unwrap(),
        multi_space: Regex::new(r"[^\S\r\n]+").unwrap(),
    })
}

pub fn clean_bamibert_text(raw: &str) -> String {
    let pats = patterns();
    let nfc: String = raw.nfc().collect();
    let no_zw = pats.zero_width.replace_all(&nfc, "");
    let no_ctrl: String = no_zw
        .chars()
        .filter(|&c| !c.is_control() || matches!(c, '\n' | '\t' | '\r'))
        .collect();
    let no_html = pats.html_tag.replace_all(&no_ctrl, " ");
    let no_url = pats.url.replace_all(&no_html, " ");
    let collapsed = pats.multi_space.replace_all(&no_url, " ");
    collapsed.trim().to_string()
}

struct LoadedBamiBert {
    tokenizer: Tokenizer,
    session: Session,
}

pub struct BamiBertManager {
    env: Environment,
    enabled: bool,
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    max_batch: usize,
    threads: usize,
    idle_secs: u64,
    inner: Arc<Mutex<Option<LoadedBamiBert>>>,
    loaded_flag: Arc<AtomicBool>,
    last_used_epoch: Arc<AtomicU64>,
}

impl BamiBertManager {
    pub fn new(
        env: Environment,
        dir: &Path,
        model_file: &str,
        enabled: bool,
        max_batch: usize,
        threads: usize,
        idle_secs: u64,
    ) -> Result<Self> {
        let model_path = dir.join(model_file);
        let tokenizer_path = dir.join("tokenizer.json");
        if enabled && (!model_path.exists() || !tokenizer_path.exists()) {
            bail!(
                "BamiBERT artifacts missing in {} (model={}, tokenizer.json)",
                dir.display(),
                model_path.display()
            );
        }

        Ok(Self {
            env,
            enabled,
            model_path,
            tokenizer_path,
            max_batch: max_batch.max(1),
            threads: threads.max(1),
            idle_secs,
            inner: Arc::new(Mutex::new(None)),
            loaded_flag: Arc::new(AtomicBool::new(false)),
            last_used_epoch: Arc::new(AtomicU64::new(0)),
        })
    }

    pub fn is_available(&self) -> bool {
        self.enabled && self.model_path.exists() && self.tokenizer_path.exists()
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded_flag.load(Ordering::Relaxed)
    }

    fn load_inner(&self) -> Result<LoadedBamiBert> {
        info!("Lazy-loading BamiBERT from {} ...", self.model_path.display());
        let mut tokenizer = Tokenizer::from_file(&self.tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed loading tokenizer.json: {e}"))?;
        let trunc = tokenizers::TruncationParams {
            max_length: MAX_LENGTH,
            ..Default::default()
        };
        tokenizer
            .with_truncation(Some(trunc))
            .map_err(|e| anyhow::anyhow!("Failed setting truncation: {e}"))?;
        tokenizer.with_padding(None);

        let mut builder = ort_err(Session::builder(&self.env))?;
        builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level2)
            .unwrap_or_else(|e| e.recover());
        builder = ort_err(builder.with_intra_threads(self.threads))?;
        builder = ort_err(builder.with_inter_threads(1))?;
        builder = ort_err(builder.with_memory_pattern(false))?;
        builder = ort_err(
            builder.with_execution_providers([ep::CPU::default().with_arena_allocator(false).build()]),
        )?;
        let session = ort_err(builder.commit_from_file(&self.model_path))
            .with_context(|| format!("Failed loading BamiBERT ONNX {}", self.model_path.display()))?;

        info!("BamiBERT ready (threads={}, max_batch={})", self.threads, self.max_batch);
        Ok(LoadedBamiBert { tokenizer, session })
    }

    pub async fn predict_batch(&self, texts: &[String]) -> Result<Vec<ClassifyItem>> {
        if !self.enabled {
            bail!("BamiBERT model is disabled on this server");
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let cleaned: Vec<String> = texts.iter().map(|t| clean_bamibert_text(t)).collect();
        let inner = Arc::clone(&self.inner);
        let loaded_flag = Arc::clone(&self.loaded_flag);
        let last_used = Arc::clone(&self.last_used_epoch);
        let max_batch = self.max_batch;

        // Serialize inference via async Mutex (Semaphore(1) behavior), then execute CPU-bound ONNX in spawn_blocking
        let mut guard = inner.lock().await;
        if guard.is_none() {
            let loaded = {
                let env = self.env.clone();
                let model_path = self.model_path.clone();
                let tokenizer_path = self.tokenizer_path.clone();
                let threads = self.threads;
                let max_b = self.max_batch;
                let idle_s = self.idle_secs;
                let loader = Self {
                    env,
                    enabled: true,
                    model_path,
                    tokenizer_path,
                    max_batch: max_b,
                    threads,
                    idle_secs: idle_s,
                    inner: Arc::new(Mutex::new(None)),
                    loaded_flag: Arc::new(AtomicBool::new(false)),
                    last_used_epoch: Arc::new(AtomicU64::new(0)),
                };
                tokio::task::spawn_blocking(move || loader.load_inner()).await??
            };
            *guard = Some(loaded);
            loaded_flag.store(true, Ordering::Release);
        }

        let mut loaded = guard.take().unwrap();
        let res = tokio::task::spawn_blocking(move || -> (LoadedBamiBert, Result<Vec<ClassifyItem>>) {
            let out = run_bamibert_batches(&mut loaded, &cleaned, max_batch);
            (loaded, out)
        })
        .await;

        match res {
            Ok((loaded_back, out)) => {
                *guard = Some(loaded_back);
                last_used.store(now_epoch_secs(), Ordering::Relaxed);
                out
            }
            Err(join_err) => {
                loaded_flag.store(false, Ordering::Release);
                Err(anyhow::anyhow!("BamiBERT inference task panicked: {join_err}"))
            }
        }
    }

    pub async fn unload_if_idle(&self, idle_secs_override: Option<u64>) -> bool {
        if !self.loaded_flag.load(Ordering::Relaxed) {
            return false;
        }
        let threshold = idle_secs_override.unwrap_or(self.idle_secs);
        let last = self.last_used_epoch.load(Ordering::Relaxed);
        if last == 0 || now_epoch_secs().saturating_sub(last) < threshold {
            return false;
        }

        let mut guard = self.inner.lock().await;
        // Re-check after acquiring lock in case a request arrived while waiting
        let last_after = self.last_used_epoch.load(Ordering::Relaxed);
        if guard.is_some() && now_epoch_secs().saturating_sub(last_after) >= threshold {
            let dropped = guard.take();
            self.loaded_flag.store(false, Ordering::Release);
            drop(dropped);
            trim_heap_to_os();
            info!("Unloaded idle BamiBERT session and trimmed memory back to OS");
            return true;
        }
        false
    }

    pub fn spawn_idle_watcher(self: &Arc<Self>) {
        if !self.enabled || self.idle_secs == 0 {
            return;
        }
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            let mut tick = interval(Duration::from_secs(60));
            loop {
                tick.tick().await;
                mgr.unload_if_idle(None).await;
            }
        });
    }
}

fn run_bamibert_batches(
    loaded: &mut LoadedBamiBert,
    cleaned: &[String],
    max_batch: usize,
) -> Result<Vec<ClassifyItem>> {
    let mut results = Vec::with_capacity(cleaned.len());

    for chunk in cleaned.chunks(max_batch) {
        let encs = loaded
            .tokenizer
            .encode_batch(chunk.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("BamiBERT tokenization failed: {e}"))?;

        let batch_n = encs.len();
        let seq_len = encs.iter().map(|e| e.get_ids().len()).max().unwrap_or(1).max(1);

        let mut input_ids = Array2::<i64>::from_elem((batch_n, seq_len), PAD_ID);
        let mut attention_mask = Array2::<i64>::zeros((batch_n, seq_len));

        for (r, enc) in encs.iter().enumerate() {
            let ids = enc.get_ids();
            let mask = enc.get_attention_mask();
            for (c, (&id, &m)) in ids.iter().zip(mask.iter()).enumerate() {
                input_ids[[r, c]] = id as i64;
                attention_mask[[r, c]] = m as i64;
            }
        }

        let ids_val = TensorRef::from_array_view(input_ids.view())?;
        let mask_val = TensorRef::from_array_view(attention_mask.view())?;
        let outputs = loaded
            .session
            .run(ort::inputs!["input_ids" => ids_val, "attention_mask" => mask_val])?;

        let sp_arr = outputs["sentiment_probs"].try_extract_array::<f32>()?;
        let tp_arr = outputs["toxicity_probs"].try_extract_array::<f32>()?;

        for i in 0..batch_n {
            let sp = [sp_arr[[i, 0]], sp_arr[[i, 1]], sp_arr[[i, 2]]];
            let tp = [
                tp_arr[[i, 0]],
                tp_arr[[i, 1]],
                tp_arr[[i, 2]],
                tp_arr[[i, 3]],
            ];
            let sent_idx = sp
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .unwrap_or(1);
            let tox_idx = tp
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            results.push(ClassifyItem {
                sentiment: (sent_idx as i8) - 1,
                toxicity: tox_idx as u8,
                sentiment_proba: sp,
                toxicity_proba: tp,
            });
        }
    }

    Ok(results)
}

#[cfg(target_env = "gnu")]
fn trim_heap_to_os() {
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(not(target_env = "gnu"))]
fn trim_heap_to_os() {}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::fs;

    #[derive(Deserialize)]
    struct GoldenSample {
        text: String,
        sentiment: i8,
        toxicity: u8,
        sentiment_proba: [f32; 3],
        toxicity_proba: [f32; 4],
    }

    #[tokio::test]
    async fn test_bamibert_golden_parity_and_idle_unload() {
        let dir = Path::new("../models/exported_model_bamibert");
        let golden_path = Path::new("../artifacts_runtime/bamibert_golden.json");
        if !dir.join("model.onnx").exists() || !golden_path.exists() {
            return;
        }
        let env = crate::models::shared_ort_env().unwrap();
        let mgr = BamiBertManager::new(env, dir, "model.onnx", true, 4, 2, 600).unwrap();
        assert!(!mgr.is_loaded());

        let golden: Vec<GoldenSample> =
            serde_json::from_str(&fs::read_to_string(golden_path).unwrap()).unwrap();
        let texts: Vec<String> = golden.iter().map(|g| g.text.clone()).collect();

        let preds = mgr.predict_batch(&texts).await.expect("bamibert predict");
        assert!(mgr.is_loaded());

        let mut max_diff = 0.0_f32;
        for (i, (p, g)) in preds.iter().zip(golden.iter()).enumerate() {
            assert_eq!(p.sentiment, g.sentiment, "sentiment mismatch at {i}: {:?}", g.text);
            assert_eq!(p.toxicity, g.toxicity, "toxicity mismatch at {i}: {:?}", g.text);
            for c in 0..3 {
                max_diff = max_diff.max((p.sentiment_proba[c] - g.sentiment_proba[c]).abs());
            }
            for c in 0..4 {
                max_diff = max_diff.max((p.toxicity_proba[c] - g.toxicity_proba[c]).abs());
            }
        }
        assert!(max_diff < 1e-4, "bamibert max_diff={max_diff}");

        // Verify unload_if_idle(0) drops session cleanly
        let unloaded = mgr.unload_if_idle(Some(0)).await;
        assert!(unloaded);
        assert!(!mgr.is_loaded());
    }
}
