use anyhow::{Context, Result};
use ndarray::{Array1, Array3};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use regex::Regex;
use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use unicode_normalization::UnicodeNormalization;

use super::oov_worker::{is_eligible_oov, EmbeddingStore, OovTracker, EMBEDDING_DIM};
use super::{ort_err, softmax_with_temp, ClassifyItem};

#[derive(Debug, Deserialize)]
struct FastTextConfigJson {
    max_len_full: usize,
    t_bar_sent: f64,
    t_bar_tox: f64,
    tau_k: [f64; 4],
}

fn ft_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)https?://\S+|www\.\S+").unwrap())
}

fn ft_ws_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s+").unwrap())
}

pub fn clean_fasttext_text(raw: &str) -> String {
    let nfc: String = raw.nfc().collect();
    let no_url = ft_url_re().replace_all(&nfc, " url ");
    let collapsed = ft_ws_re().replace_all(&no_url, " ");
    collapsed.trim().to_string()
}

#[inline]
fn is_word_char(ch: char) -> bool {
    ch.is_alphabetic() || ch.is_numeric()
}

pub fn tokenize_fasttext(cleaned: &str) -> Vec<String> {
    if cleaned.is_empty() {
        return Vec::new();
    }
    let mut tokens = Vec::new();
    for chunk in cleaned.split(' ') {
        if chunk.is_empty() {
            continue;
        }
        if !chunk.chars().any(is_word_char) {
            tokens.push(chunk.to_string());
            continue;
        }

        let char_offsets: Vec<(usize, char)> = chunk.char_indices().collect();
        let mut start_idx = 0;
        while start_idx < char_offsets.len() && !is_word_char(char_offsets[start_idx].1) {
            start_idx += 1;
        }
        let mut end_idx = char_offsets.len();
        while end_idx > start_idx && !is_word_char(char_offsets[end_idx - 1].1) {
            end_idx -= 1;
        }

        let byte_start = char_offsets[start_idx].0;
        let byte_end = if end_idx < char_offsets.len() {
            char_offsets[end_idx].0
        } else {
            chunk.len()
        };

        if start_idx > 0 {
            tokens.push(chunk[..byte_start].to_string());
        }
        tokens.push(chunk[byte_start..byte_end].to_string());
        if end_idx < char_offsets.len() {
            tokens.push(chunk[byte_end..].to_string());
        }
    }
    tokens
}

pub struct FastTextEngine {
    session: Mutex<Session>,
    store: Arc<RwLock<EmbeddingStore>>,
    tracker: Arc<OovTracker>,
    max_len: usize,
    t_sent: f64,
    t_tox: f64,
    tau_k: [f64; 4],
}

impl FastTextEngine {
    pub fn load(
        env: &Environment,
        fasttext_dir: &Path,
        store: Arc<RwLock<EmbeddingStore>>,
        tracker: Arc<OovTracker>,
        threads: usize,
    ) -> Result<Self> {
        let cfg_bytes = fs::read(fasttext_dir.join("config.json"))
            .context("Failed reading fasttext config.json")?;
        let cfg: FastTextConfigJson = serde_json::from_slice(&cfg_bytes)?;

        let onnx_path = fasttext_dir.join("parallel_net.onnx");
        let mut builder = ort_err(Session::builder(env))?;
        builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .unwrap_or_else(|e| e.recover());
        builder = ort_err(builder.with_intra_threads(threads))?;
        builder = ort_err(builder.with_inter_threads(1))?;
        let session = ort_err(builder.commit_from_file(&onnx_path))
            .with_context(|| format!("Failed loading {}", onnx_path.display()))?;

        Ok(Self {
            session: Mutex::new(session),
            store,
            tracker,
            max_len: cfg.max_len_full,
            t_sent: cfg.t_bar_sent,
            t_tox: cfg.t_bar_tox,
            tau_k: cfg.tau_k,
        })
    }

    pub fn predict_batch(&self, texts: &[String]) -> Result<Vec<ClassifyItem>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let batch_n = texts.len();
        let token_lists: Vec<Vec<String>> = texts
            .iter()
            .map(|t| {
                let mut toks = tokenize_fasttext(&clean_fasttext_text(t));
                toks.truncate(self.max_len);
                toks
            })
            .collect();

        let actual_lens: Vec<i64> = token_lists.iter().map(|t| t.len().max(1) as i64).collect();
        let seq_len = actual_lens.iter().copied().max().unwrap_or(1) as usize;

        let mut x = Array3::<f32>::zeros((batch_n, seq_len, EMBEDDING_DIM));
        let mut unseen_all: Vec<String> = Vec::new();
        {
            let store = self.store.read().unwrap();
            let x_slice = x.as_slice_mut().unwrap();
            for (r, toks) in token_lists.iter().enumerate() {
                let mut comment_missing: HashSet<String> = HashSet::new();
                for (c, tok) in toks.iter().enumerate() {
                    if let Some(vec) = store.vector_of(tok) {
                        let dst_start = (r * seq_len + c) * EMBEDDING_DIM;
                        x_slice[dst_start..dst_start + EMBEDDING_DIM].copy_from_slice(vec);
                    } else if is_eligible_oov(tok) && comment_missing.insert(tok.clone()) {
                        unseen_all.push(tok.clone());
                    }
                }
            }
        }
        if !unseen_all.is_empty() {
            self.tracker.record_comment_oov(&unseen_all);
        }

        let len_arr = Array1::from_vec(actual_lens);
        let x_val = TensorRef::from_array_view(x.view())?;
        let len_val = TensorRef::from_array_view(len_arr.view())?;

        let (sent_logits, tox_logits) = {
            let mut session = self.session.lock().unwrap();
            let outputs = session.run(ort::inputs!["x" => x_val, "actual_len" => len_val])?;
            let ls = outputs["logits_sent"].try_extract_array::<f32>()?.to_owned();
            let lt = outputs["logits_tox"].try_extract_array::<f32>()?.to_owned();
            (ls, lt)
        };

        let mut results = Vec::with_capacity(batch_n);
        for i in 0..batch_n {
            let ls_row = [sent_logits[[i, 0]], sent_logits[[i, 1]], sent_logits[[i, 2]]];
            let lt_row = [
                tox_logits[[i, 0]],
                tox_logits[[i, 1]],
                tox_logits[[i, 2]],
                tox_logits[[i, 3]],
            ];
            let sp64 = softmax_with_temp(&ls_row, self.t_sent);
            let tp64 = softmax_with_temp(&lt_row, self.t_tox);

            let sp = [sp64[0] as f32, sp64[1] as f32, sp64[2] as f32];
            let tp = [tp64[0] as f32, tp64[1] as f32, tp64[2] as f32, tp64[3] as f32];

            let sent_idx = sp64
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .unwrap_or(1);
            let tox_idx = tp64
                .iter()
                .enumerate()
                .map(|(idx, &p)| (idx, p * self.tau_k[idx]))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            results.push(ClassifyItem {
                sentiment: (sent_idx as i8) - 1,
                toxicity: tox_idx as u8,
                sentiment_proba: sp,
                toxicity_proba: tp,
            });
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct GoldenSample {
        text: String,
        sentiment: i8,
        toxicity: u8,
        sentiment_proba: [f32; 3],
        toxicity_proba: [f32; 4],
    }

    #[test]
    fn test_fasttext_golden_parity() {
        let dir = Path::new("../artifacts_runtime/fasttext");
        let tmp = tempfile::tempdir().unwrap();
        let env = crate::models::shared_ort_env().unwrap();
        let (tracker, lt, lv) = OovTracker::init(tmp.path(), 2, 100).unwrap();
        let tracker = Arc::new(tracker);
        let store = Arc::new(RwLock::new(EmbeddingStore::load(dir, &lt, &lv).unwrap()));
        let engine = FastTextEngine::load(&env, dir, Arc::clone(&store), Arc::clone(&tracker), 2)
            .expect("load fasttext");

        let golden_raw = fs::read_to_string(dir.join("golden_fasttext.json")).unwrap();
        let golden: Vec<GoldenSample> = serde_json::from_str(&golden_raw).unwrap();
        let texts: Vec<String> = golden.iter().map(|g| g.text.clone()).collect();

        let preds = engine.predict_batch(&texts).expect("predict");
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
        assert!(max_diff < 1e-4, "fasttext max_diff={max_diff}");
        assert!(tracker.stats(false).pending_total > 0);
    }
}
