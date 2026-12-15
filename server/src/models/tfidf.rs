use anyhow::{bail, Context, Result};
use half::f16;
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

use super::ClassifyItem;

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;
const STRIP_CHARS: &[char] = &[
    '"', ',', ';', ':', '!', '?', '(', ')', '[', ']', '{', '}', '<', '>', '«', '»',
];

pub fn fnv1a_64(text: &str) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in text.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    if h == 0 { 1 } else { h }
}

#[derive(Debug, Deserialize)]
struct TfidfMeta {
    version: String,
    word_slots: usize,
    char_slots: usize,
    num_selected: usize,
    num_folds: usize,
    sent_biases: [[f64; 3]; 5],
    sent_platt_a: [[f64; 3]; 5],
    sent_platt_b: [[f64; 3]; 5],
    tox_biases: [[f64; 4]; 5],
    tox_platt_a: [[f64; 4]; 5],
    tox_platt_b: [[f64; 4]; 5],
    tox_thresholds: [f64; 4],
}

struct HashTable {
    hash_lo: Vec<u32>,
    hash_hi: Vec<u32>,
    idf: Vec<f32>,
    feat_idx: Vec<i32>,
}

impl HashTable {
    #[inline]
    fn lookup(&self, term: &str) -> Option<(usize, f32, i32)> {
        let h = fnv1a_64(term);
        let lo = (h & 0xffff_ffff) as u32;
        let hi = (h >> 32) as u32;
        let mask = self.hash_lo.len() - 1;
        let mut pos = (lo as usize) & mask;
        loop {
            let slo = self.hash_lo[pos];
            let shi = self.hash_hi[pos];
            if slo == 0 && shi == 0 {
                return None;
            }
            if slo == lo && shi == hi {
                return Some((pos, self.idf[pos], self.feat_idx[pos]));
            }
            pos = (pos + 1) & mask;
        }
    }
}

pub struct TfidfEngine {
    version: String,
    word_table: HashTable,
    char_table: HashTable,
    weights_f16: Vec<u16>,
    meta: TfidfMeta,
    meta_bytes: Vec<u8>,
    vocab_path: PathBuf,
    weights_path: PathBuf,
}

fn read_u32_vec(bytes: &[u8], count: usize, offset: &mut usize) -> Result<Vec<u32>> {
    let need = count * 4;
    if *offset + need > bytes.len() {
        bail!("Unexpected EOF reading u32 array in tfidf_vocab.bin");
    }
    let slice = &bytes[*offset..*offset + need];
    *offset += need;
    Ok(slice
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_f32_vec(bytes: &[u8], count: usize, offset: &mut usize) -> Result<Vec<f32>> {
    let need = count * 4;
    if *offset + need > bytes.len() {
        bail!("Unexpected EOF reading f32 array in tfidf_vocab.bin");
    }
    let slice = &bytes[*offset..*offset + need];
    *offset += need;
    Ok(slice
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn read_i32_vec(bytes: &[u8], count: usize, offset: &mut usize) -> Result<Vec<i32>> {
    let need = count * 4;
    if *offset + need > bytes.len() {
        bail!("Unexpected EOF reading i32 array in tfidf_vocab.bin");
    }
    let slice = &bytes[*offset..*offset + need];
    *offset += need;
    Ok(slice
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

struct CleanerPatterns {
    html: Regex,
    url_proto: Regex,
    url_any: Regex,
    timestamp: Regex,
    sys_err: Regex,
    multispace: Regex,
}

fn cleaner_patterns() -> &'static CleanerPatterns {
    static PATS: OnceLock<CleanerPatterns> = OnceLock::new();
    PATS.get_or_init(|| CleanerPatterns {
        html: Regex::new(r"<[^>]+>").unwrap(),
        url_proto: Regex::new(r"(?i)^(?:https?://|ftp://|www\.)").unwrap(),
        url_any: Regex::new(
            r"(?i)(?:https?://|ftp://|www\.)\S+|[a-zA-Z0-9.-]+\.(?:com|vn|net|org|edu|gov|io|ly|me)(?:/\S*)?",
        )
        .unwrap(),
        timestamp: Regex::new(
            r"(?i)\b(?:\d{1,2}[:h]\d{2}(?::\d{2})?(?:\s?[ap]m)?|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
        )
        .unwrap(),
        sys_err: Regex::new(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\u{200b}\u{200c}\u{200d}\u{feff}]")
            .unwrap(),
        multispace: Regex::new(r"\s+").unwrap(),
    })
}

fn replace_urls_exact(text: &str, pats: &CleanerPatterns) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    let mut last_copied = 0;

    while pos < text.len() {
        let Some(m) = pats.url_any.find_at(text, pos) else {
            break;
        };
        let matched = m.as_str();
        let is_proto = pats.url_proto.is_match(matched);
        let boundary_ok = if is_proto || m.start() == 0 {
            true
        } else {
            let prev = text[..m.start()].chars().next_back().unwrap_or(' ');
            !(prev.is_alphanumeric() || prev == '_')
        };

        if boundary_ok {
            out.push_str(&text[last_copied..m.start()]);
            out.push(' ');
            last_copied = m.end();
            pos = m.end();
        } else if let Some(ch) = text[m.start()..].chars().next() {
            pos = m.start() + ch.len_utf8();
        } else {
            break;
        }
    }
    out.push_str(&text[last_copied..]);
    out
}

pub fn clean_tfidf_text(raw: &str) -> String {
    let pats = cleaner_patterns();
    let nfc: String = raw.nfc().collect();
    let no_html = pats.html.replace_all(&nfc, " ");
    let no_url = replace_urls_exact(&no_html, pats);
    let no_ts = pats.timestamp.replace_all(&no_url, " ");
    let no_sys = pats.sys_err.replace_all(&no_ts, "");
    let collapsed = pats.multispace.replace_all(&no_sys, " ");
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        "<empty_comment>".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn social_word_tokenizer(text: &str) -> Vec<&str> {
    let mut tokens: Vec<&str> = Vec::new();
    for raw_tok in text.split_whitespace() {
        let tok = raw_tok.trim_matches(STRIP_CHARS);
        if !tok.is_empty() {
            tokens.push(tok);
        }
    }
    if tokens.is_empty() {
        tokens.push("<empty>");
    }
    tokens
}

impl TfidfEngine {
    pub fn load(dir: &Path) -> Result<Self> {
        let meta_path = dir.join("tfidf_meta.json");
        let vocab_path = dir.join("tfidf_vocab.bin");
        let weights_path = dir.join("tfidf_weights.bin");

        let meta_bytes = fs::read(&meta_path)
            .with_context(|| format!("Failed reading {}", meta_path.display()))?;
        let meta: TfidfMeta = serde_json::from_slice(&meta_bytes)
            .with_context(|| format!("Failed parsing {}", meta_path.display()))?;

        if !meta.word_slots.is_power_of_two() || !meta.char_slots.is_power_of_two() {
            bail!("TF-IDF slot counts must be powers of 2");
        }
        if meta.num_folds != 5 {
            bail!("Expected 5 TF-IDF folds, got {}", meta.num_folds);
        }

        let vocab_bytes = fs::read(&vocab_path)
            .with_context(|| format!("Failed reading {}", vocab_path.display()))?;
        let expected_vocab_bytes = (meta.word_slots + meta.char_slots) * 16;
        if vocab_bytes.len() != expected_vocab_bytes {
            bail!(
                "tfidf_vocab.bin size mismatch: expected {expected_vocab_bytes}, got {}",
                vocab_bytes.len()
            );
        }

        let mut off = 0;
        let word_table = HashTable {
            hash_lo: read_u32_vec(&vocab_bytes, meta.word_slots, &mut off)?,
            hash_hi: read_u32_vec(&vocab_bytes, meta.word_slots, &mut off)?,
            idf: read_f32_vec(&vocab_bytes, meta.word_slots, &mut off)?,
            feat_idx: read_i32_vec(&vocab_bytes, meta.word_slots, &mut off)?,
        };
        let char_table = HashTable {
            hash_lo: read_u32_vec(&vocab_bytes, meta.char_slots, &mut off)?,
            hash_hi: read_u32_vec(&vocab_bytes, meta.char_slots, &mut off)?,
            idf: read_f32_vec(&vocab_bytes, meta.char_slots, &mut off)?,
            feat_idx: read_i32_vec(&vocab_bytes, meta.char_slots, &mut off)?,
        };

        let w_bytes = fs::read(&weights_path)
            .with_context(|| format!("Failed reading {}", weights_path.display()))?;
        let expected_w_bytes = meta.num_selected * 35 * 2;
        if w_bytes.len() != expected_w_bytes {
            bail!(
                "tfidf_weights.bin size mismatch: expected {expected_w_bytes}, got {}",
                w_bytes.len()
            );
        }
        let weights_f16: Vec<u16> = w_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        Ok(Self {
            version: meta.version.clone(),
            word_table,
            char_table,
            weights_f16,
            meta,
            meta_bytes,
            vocab_path,
            weights_path,
        })
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn meta_bytes(&self) -> &[u8] {
        &self.meta_bytes
    }

    pub fn vocab_path(&self) -> &Path {
        &self.vocab_path
    }

    pub fn weights_path(&self) -> &Path {
        &self.weights_path
    }

    pub fn predict_one(&self, raw: &str) -> ClassifyItem {
        let cleaned = clean_tfidf_text(raw);
        let words = social_word_tokenizer(&cleaned);

        // Word n-grams (1, 2)
        let mut word_counts: HashMap<usize, (u32, f32, i32)> = HashMap::with_capacity(words.len() * 2);
        let mut bigram_buf = String::with_capacity(64);
        for i in 0..words.len() {
            if let Some((slot, idf, fidx)) = self.word_table.lookup(words[i]) {
                word_counts
                    .entry(slot)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, idf, fidx));
            }
            if i + 1 < words.len() {
                bigram_buf.clear();
                bigram_buf.push_str(words[i]);
                bigram_buf.push(' ');
                bigram_buf.push_str(words[i + 1]);
                if let Some((slot, idf, fidx)) = self.word_table.lookup(&bigram_buf) {
                    word_counts
                        .entry(slot)
                        .and_modify(|e| e.0 += 1)
                        .or_insert((1, idf, fidx));
                }
            }
        }

        let mut w_norm_sq = 0.0_f64;
        let mut w_vals: Vec<(usize, f64)> = Vec::with_capacity(word_counts.len());
        for (_, (cnt, idf, fidx)) in word_counts {
            let v = (1.0 + (cnt as f64).ln()) * (idf as f64);
            w_norm_sq += v * v;
            if fidx >= 0 {
                w_vals.push((fidx as usize, v));
            }
        }

        // Char n-grams (2, 5) on Unicode scalar values (char byte offsets)
        let char_offsets: Vec<usize> = cleaned
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(cleaned.len()))
            .collect();
        let n_chars = char_offsets.len() - 1;
        let mut char_counts: HashMap<usize, (u32, f32, i32)> = HashMap::with_capacity(n_chars * 3);
        for ng in 2..=5 {
            if n_chars < ng {
                break;
            }
            for i in 0..=(n_chars - ng) {
                let gram = &cleaned[char_offsets[i]..char_offsets[i + ng]];
                if let Some((slot, idf, fidx)) = self.char_table.lookup(gram) {
                    char_counts
                        .entry(slot)
                        .and_modify(|e| e.0 += 1)
                        .or_insert((1, idf, fidx));
                }
            }
        }

        let mut c_norm_sq = 0.0_f64;
        let mut c_vals: Vec<(usize, f64)> = Vec::with_capacity(char_counts.len());
        for (_, (cnt, idf, fidx)) in char_counts {
            let v = (1.0 + (cnt as f64).ln()) * (idf as f64);
            c_norm_sq += v * v;
            if fidx >= 0 {
                c_vals.push((fidx as usize, v));
            }
        }

        let mut acc = [0.0_f64; 35];
        if w_norm_sq > 0.0 {
            let inv_w = 1.0 / w_norm_sq.sqrt();
            for (fidx, v) in w_vals {
                let val = v * inv_w;
                let row = &self.weights_f16[fidx * 35..(fidx + 1) * 35];
                for j in 0..35 {
                    acc[j] += val * (f16::from_bits(row[j]).to_f32() as f64);
                }
            }
        }
        if c_norm_sq > 0.0 {
            let inv_c = 1.0 / c_norm_sq.sqrt();
            for (fidx, v) in c_vals {
                let val = v * inv_c;
                let row = &self.weights_f16[fidx * 35..(fidx + 1) * 35];
                for j in 0..35 {
                    acc[j] += val * (f16::from_bits(row[j]).to_f32() as f64);
                }
            }
        }

        // 5-fold Platt calibration: Sentiment (3 classes)
        let mut sp_sum = [0.0_f64; 3];
        for f in 0..5 {
            let mut raw_p = [0.0_f64; 3];
            let mut s = 0.0_f64;
            for c in 0..3 {
                let df = acc[f * 3 + c] + self.meta.sent_biases[f][c];
                let z = (self.meta.sent_platt_a[f][c] * df + self.meta.sent_platt_b[f][c])
                    .clamp(-60.0, 60.0);
                let p = 1.0 / (1.0 + z.exp());
                raw_p[c] = p;
                s += p;
            }
            for c in 0..3 {
                sp_sum[c] += if s > 0.0 { raw_p[c] / s } else { 1.0 / 3.0 };
            }
        }
        let sp = [
            (sp_sum[0] / 5.0) as f32,
            (sp_sum[1] / 5.0) as f32,
            (sp_sum[2] / 5.0) as f32,
        ];

        // 5-fold Platt calibration: Toxicity (4 classes)
        let mut tp_sum = [0.0_f64; 4];
        for f in 0..5 {
            let mut raw_p = [0.0_f64; 4];
            let mut s = 0.0_f64;
            for c in 0..4 {
                let df = acc[15 + f * 4 + c] + self.meta.tox_biases[f][c];
                let z = (self.meta.tox_platt_a[f][c] * df + self.meta.tox_platt_b[f][c])
                    .clamp(-60.0, 60.0);
                let p = 1.0 / (1.0 + z.exp());
                raw_p[c] = p;
                s += p;
            }
            for c in 0..4 {
                tp_sum[c] += if s > 0.0 { raw_p[c] / s } else { 0.25 };
            }
        }
        let tp = [
            (tp_sum[0] / 5.0) as f32,
            (tp_sum[1] / 5.0) as f32,
            (tp_sum[2] / 5.0) as f32,
            (tp_sum[3] / 5.0) as f32,
        ];

        let sent_idx = sp
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(1);
        let tox_idx = tp
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, (p as f64) * self.meta.tox_thresholds[i]))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);

        ClassifyItem {
            sentiment: (sent_idx as i8) - 1,
            toxicity: tox_idx as u8,
            sentiment_proba: sp,
            toxicity_proba: tp,
        }
    }

    pub fn predict_batch(&self, texts: &[String]) -> Vec<ClassifyItem> {
        texts.iter().map(|t| self.predict_one(t)).collect()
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
    fn test_tfidf_golden_parity() {
        let dir = Path::new("../artifacts_runtime/tfidf");
        let engine = TfidfEngine::load(dir).expect("load tfidf");
        let golden_raw = fs::read_to_string(dir.join("golden_tfidf.json")).expect("read golden");
        let golden: Vec<GoldenSample> = serde_json::from_str(&golden_raw).expect("parse golden");
        assert!(!golden.is_empty());

        let mut max_diff = 0.0_f32;
        for (i, g) in golden.iter().enumerate() {
            let pred = engine.predict_one(&g.text);
            assert_eq!(
                pred.sentiment, g.sentiment,
                "sentiment mismatch at sample {i}: {:?}",
                g.text
            );
            assert_eq!(
                pred.toxicity, g.toxicity,
                "toxicity mismatch at sample {i}: {:?}",
                g.text
            );
            for c in 0..3 {
                max_diff = max_diff.max((pred.sentiment_proba[c] - g.sentiment_proba[c]).abs());
            }
            for c in 0..4 {
                max_diff = max_diff.max((pred.toxicity_proba[c] - g.toxicity_proba[c]).abs());
            }
        }
        assert!(max_diff < 1e-3, "max probability diff {max_diff} >= 1e-3");
    }

    #[test]
    fn test_vietnamese_dot_domain_not_stripped() {
        let cleaned = clean_tfidf_text("tôi.vn và xem abc.com đi");
        assert_eq!(cleaned, "tôi.vn và xem đi");
    }
}
