use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use tokio::time::{interval, Duration};
use tracing::{info, warn};

use super::now_epoch_secs;
use super::tfidf::fnv1a_64;

pub const EMBEDDING_DIM: usize = 300;
const IDX_MAGIC: &[u8; 8] = b"FTIDX001";

#[derive(Debug, Clone, serde::Serialize)]
pub struct OovStats {
    pub index_available: bool,
    pub learned_count: usize,
    pub pending_total: usize,
    pub pending_eligible: usize,
    pub max_learned: usize,
}

pub struct EmbeddingStore {
    pub token_to_id: HashMap<String, usize>,
    pub vectors: Vec<f32>,
    pub base_vocab_size: usize,
}

impl EmbeddingStore {
    pub fn load(fasttext_dir: &Path, learned_tokens: &[String], learned_vectors: &[f32]) -> Result<Self> {
        let tok_path = fasttext_dir.join("token_to_id.json");
        let emb_path = fasttext_dir.join("embeddings.bin");

        let tok_bytes = fs::read(&tok_path)
            .with_context(|| format!("Failed reading {}", tok_path.display()))?;
        let mut token_to_id: HashMap<String, usize> = serde_json::from_slice(&tok_bytes)
            .with_context(|| format!("Failed parsing {}", tok_path.display()))?;
        let base_vocab_size = token_to_id.len();

        let emb_bytes = fs::read(&emb_path)
            .with_context(|| format!("Failed reading {}", emb_path.display()))?;
        let expected = base_vocab_size * EMBEDDING_DIM * 4;
        if emb_bytes.len() != expected {
            bail!(
                "embeddings.bin size mismatch: expected {expected}, got {}",
                emb_bytes.len()
            );
        }

        let mut vectors: Vec<f32> = emb_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // Append persisted learned OOV words cleanly without duplicating existing keys
        for (i, tok) in learned_tokens.iter().enumerate() {
            if !token_to_id.contains_key(tok) {
                let id = token_to_id.len();
                let start = i * EMBEDDING_DIM;
                let end = start + EMBEDDING_DIM;
                if end <= learned_vectors.len() {
                    token_to_id.insert(tok.clone(), id);
                    vectors.extend_from_slice(&learned_vectors[start..end]);
                }
            }
        }

        Ok(Self {
            token_to_id,
            vectors,
            base_vocab_size,
        })
    }

    pub fn append_learned(&mut self, entries: &[(String, [f32; EMBEDDING_DIM])]) {
        for (tok, vec) in entries {
            if !self.token_to_id.contains_key(tok) {
                let id = self.token_to_id.len();
                self.token_to_id.insert(tok.clone(), id);
                self.vectors.extend_from_slice(vec);
            }
        }
    }

    #[inline]
    pub fn vector_of(&self, token: &str) -> Option<&[f32]> {
        self.token_to_id.get(token).map(|&id| {
            let start = id * EMBEDDING_DIM;
            &self.vectors[start..start + EMBEDDING_DIM]
        })
    }
}

pub fn is_eligible_oov(token: &str) -> bool {
    if token == "url" || token.is_empty() {
        return false;
    }
    let char_count = token.chars().count();
    if !(2..=40).contains(&char_count) {
        return false;
    }
    token.chars().any(|c| c.is_alphabetic())
}

pub struct OovTracker {
    pending: Mutex<HashMap<String, u32>>,
    dirty: AtomicBool,
    pending_path: PathBuf,
    learned_json_path: PathBuf,
    learned_bin_path: PathBuf,
    min_freq: u32,
    max_learned: usize,
    learned_count: AtomicUsize,
}

impl OovTracker {
    pub fn init(data_dir: &Path, min_freq: u32, max_learned: usize) -> Result<(Self, Vec<String>, Vec<f32>)> {
        fs::create_dir_all(data_dir)
            .with_context(|| format!("Failed creating OOV dir {}", data_dir.display()))?;

        let pending_path = data_dir.join("oov_pending.json");
        let learned_json_path = data_dir.join("oov_learned.json");
        let learned_bin_path = data_dir.join("oov_learned.bin");

        let pending: HashMap<String, u32> = if pending_path.exists() {
            let raw = fs::read(&pending_path)?;
            serde_json::from_slice(&raw).unwrap_or_default()
        } else {
            HashMap::new()
        };

        let (mut learned_tokens, mut learned_vectors) = if learned_json_path.exists() && learned_bin_path.exists() {
            let raw_json = fs::read(&learned_json_path)?;
            let toks: Vec<String> = serde_json::from_slice(&raw_json).unwrap_or_default();
            let raw_bin = fs::read(&learned_bin_path)?;
            let vecs: Vec<f32> = raw_bin
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let usable = toks.len().min(vecs.len() / EMBEDDING_DIM);
            (
                toks.into_iter().take(usable).collect(),
                vecs.into_iter().take(usable * EMBEDDING_DIM).collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        if learned_tokens.len() > max_learned {
            learned_tokens.truncate(max_learned);
            learned_vectors.truncate(max_learned * EMBEDDING_DIM);
        }

        let learned_len = learned_tokens.len();
        let tracker = Self {
            pending: Mutex::new(pending),
            dirty: AtomicBool::new(false),
            pending_path,
            learned_json_path,
            learned_bin_path,
            min_freq: min_freq.max(1),
            max_learned,
            learned_count: AtomicUsize::new(learned_len),
        };
        Ok((tracker, learned_tokens, learned_vectors))
    }

    pub fn record_comment_oov(&self, tokens: &[String]) {
        if tokens.is_empty() || self.learned_count.load(Ordering::Relaxed) >= self.max_learned {
            return;
        }
        let mut guard = self.pending.lock().unwrap();
        let mut changed = false;
        for tok in tokens {
            if guard.len() >= 200_000 && !guard.contains_key(tok) {
                continue;
            }
            let entry = guard.entry(tok.clone()).or_insert(0);
            *entry = entry.saturating_add(1);
            changed = true;
        }
        if changed {
            self.dirty.store(true, Ordering::Relaxed);
        }
    }

    pub fn flush_pending(&self) -> Result<()> {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let snapshot = {
            let guard = self.pending.lock().unwrap();
            serde_json::to_vec(&*guard)?
        };
        let tmp = self.pending_path.with_extension("json.tmp");
        fs::write(&tmp, &snapshot)?;
        fs::rename(&tmp, &self.pending_path)?;
        Ok(())
    }

    pub fn stats(&self, index_available: bool) -> OovStats {
        let guard = self.pending.lock().unwrap();
        let pending_total = guard.len();
        let pending_eligible = guard.values().filter(|&&c| c >= self.min_freq).count();
        OovStats {
            index_available,
            learned_count: self.learned_count.load(Ordering::Relaxed),
            pending_total,
            pending_eligible,
            max_learned: self.max_learned,
        }
    }

    pub fn eligible_candidates(&self, limit: usize) -> Vec<String> {
        let cur = self.learned_count.load(Ordering::Relaxed);
        if cur >= self.max_learned {
            return Vec::new();
        }
        let cap = (self.max_learned - cur).min(limit);
        let guard = self.pending.lock().unwrap();
        let mut cands: Vec<(&String, u32)> = guard
            .iter()
            .filter(|(_, &cnt)| cnt >= self.min_freq)
            .map(|(k, &cnt)| (k, cnt))
            .collect();
        cands.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        cands.into_iter().take(cap).map(|(k, _)| k.clone()).collect()
    }

    pub fn commit_learned(
        &self,
        resolved: &[(String, [f32; EMBEDDING_DIM])],
        store: &RwLock<EmbeddingStore>,
    ) -> Result<usize> {
        if resolved.is_empty() {
            return Ok(0);
        }

        // Load existing learned tokens so file stay self-consistent
        let mut all_tokens: Vec<String> = if self.learned_json_path.exists() {
            serde_json::from_slice(&fs::read(&self.learned_json_path)?).unwrap_or_default()
        } else {
            Vec::new()
        };
        let existing_set: HashSet<String> = all_tokens.iter().cloned().collect();

        let mut new_entries: Vec<(String, [f32; EMBEDDING_DIM])> = Vec::new();
        for (tok, vec) in resolved {
            if all_tokens.len() >= self.max_learned {
                break;
            }
            if !existing_set.contains(tok) {
                all_tokens.push(tok.clone());
                new_entries.push((tok.clone(), *vec));
            }
        }

        if !new_entries.is_empty() {
            // Append raw vectors first (or rewrite safely), then atomically update JSON
            let mut existing_bytes = if self.learned_bin_path.exists() {
                fs::read(&self.learned_bin_path)?
            } else {
                Vec::new()
            };
            let usable_bytes = existing_set.len() * EMBEDDING_DIM * 4;
            existing_bytes.truncate(usable_bytes);
            existing_bytes.reserve(new_entries.len() * EMBEDDING_DIM * 4);
            for (_, vec) in &new_entries {
                for &v in vec {
                    existing_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            let tmp_bin = self.learned_bin_path.with_extension("bin.tmp");
            fs::write(&tmp_bin, &existing_bytes)?;
            fs::rename(&tmp_bin, &self.learned_bin_path)?;

            let tmp_json = self.learned_json_path.with_extension("json.tmp");
            fs::write(&tmp_json, serde_json::to_vec(&all_tokens)?)?;
            fs::rename(&tmp_json, &self.learned_json_path)?;

            {
                let mut w = store.write().unwrap();
                w.append_learned(&new_entries);
            }
            self.learned_count.store(all_tokens.len(), Ordering::Relaxed);
        }

        {
            let mut guard = self.pending.lock().unwrap();
            for (tok, _) in resolved {
                guard.remove(tok);
            }
            self.dirty.store(true, Ordering::Release);
        }
        self.flush_pending()?;

        Ok(new_entries.len())
    }
}

pub struct FastTextDiskIndex {
    dim: usize,
    nwords: u32,
    bucket: u32,
    minn: usize,
    maxn: usize,
    matrix_byte_offset: u64,
    entries: Vec<(u64, u32)>,
}

fn fasttext_subword_hash32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in bytes {
        let signed_b = b as i8 as i32 as u32;
        h = (h ^ signed_b).wrapping_mul(16777619);
    }
    h
}

impl FastTextDiskIndex {
    pub fn load(idx_path: &Path) -> Result<Self> {
        let mut f = File::open(idx_path)
            .with_context(|| format!("Failed opening {}", idx_path.display()))?;
        let mut header = [0u8; 48];
        f.read_exact(&mut header)?;
        if &header[0..8] != IDX_MAGIC {
            bail!("Invalid FTIDX001 magic in {}", idx_path.display());
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([header[off], header[off + 1], header[off + 2], header[off + 3]])
        };
        let u64_at = |off: usize| -> u64 {
            u64::from_le_bytes([
                header[off],
                header[off + 1],
                header[off + 2],
                header[off + 3],
                header[off + 4],
                header[off + 5],
                header[off + 6],
                header[off + 7],
            ])
        };

        let dim = u32_at(8) as usize;
        let nwords = u32_at(12);
        let bucket = u32_at(16);
        let minn = u32_at(20) as usize;
        let maxn = u32_at(24) as usize;
        let matrix_byte_offset = u64_at(32);
        let num_entries = u64_at(40) as usize;

        if dim != EMBEDDING_DIM {
            bail!("Unexpected fastText dim {dim} != {EMBEDDING_DIM}");
        }

        let mut raw = vec![0u8; num_entries * 12];
        f.read_exact(&mut raw)?;
        let mut entries = Vec::with_capacity(num_entries);
        for chunk in raw.chunks_exact(12) {
            let h = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let wid = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
            entries.push((h, wid));
        }

        Ok(Self {
            dim,
            nwords,
            bucket,
            minn,
            maxn,
            matrix_byte_offset,
            entries,
        })
    }

    pub fn compute_row_ids(&self, token: &str) -> Vec<u32> {
        let mut row_ids = Vec::new();
        let h64 = fnv1a_64(token);
        if let Ok(pos) = self.entries.binary_search_by_key(&h64, |&(h, _)| h) {
            row_ids.push(self.entries[pos].1);
        }
        if token == "</s>" || self.maxn == 0 || self.bucket == 0 {
            return row_ids;
        }

        let wrapped = format!("<{token}>");
        let char_offsets: Vec<usize> = wrapped
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(wrapped.len()))
            .collect();
        let c_len = char_offsets.len() - 1;

        for i in 0..c_len {
            for n in 1..=self.maxn {
                let j = i + n;
                if j > c_len {
                    break;
                }
                if n >= self.minn && !(n == 1 && (i == 0 || j == c_len)) {
                    let sub_bytes = &wrapped.as_bytes()[char_offsets[i]..char_offsets[j]];
                    let sub_id = self.nwords + (fasttext_subword_hash32(sub_bytes) % self.bucket);
                    row_ids.push(sub_id);
                }
            }
        }
        row_ids
    }

    pub fn lookup_vector(&self, bin_file: &mut File, token: &str) -> Result<[f32; EMBEDDING_DIM]> {
        let row_ids = self.compute_row_ids(token);
        if row_ids.is_empty() {
            return Ok([0.0f32; EMBEDDING_DIM]);
        }

        let mut acc = [0.0f32; EMBEDDING_DIM];
        let mut row_buf = vec![0u8; self.dim * 4];
        let row_bytes = (self.dim * 4) as u64;

        for rid in &row_ids {
            let offset = self.matrix_byte_offset + (*rid as u64) * row_bytes;
            bin_file.seek(SeekFrom::Start(offset))?;
            bin_file.read_exact(&mut row_buf)?;
            for (i, chunk) in row_buf.chunks_exact(4).enumerate() {
                acc[i] += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }

        let inv = 1.0 / (row_ids.len() as f32);
        for v in &mut acc {
            *v *= inv;
        }
        Ok(acc)
    }
}

pub fn run_oov_idle_cycle(
    idx_path: &Path,
    bin_path: &Path,
    tracker: &OovTracker,
    store: &RwLock<EmbeddingStore>,
    last_activity: &AtomicU64,
    idle_secs: u64,
    max_per_round: usize,
) -> Result<usize> {
    let candidates = tracker.eligible_candidates(max_per_round);
    if candidates.is_empty() {
        return Ok(0);
    }

    let index = FastTextDiskIndex::load(idx_path)?;
    let mut bin_file = File::open(bin_path)
        .with_context(|| format!("Failed opening {}", bin_path.display()))?;

    let mut resolved = Vec::with_capacity(candidates.len());
    for tok in candidates {
        if idle_secs > 0 && now_epoch_secs().saturating_sub(last_activity.load(Ordering::Relaxed)) < idle_secs {
            info!("User traffic detected; yielding idle OOV lookup early ({} resolved)", resolved.len());
            break;
        }
        let vec = index.lookup_vector(&mut bin_file, &tok)?;
        resolved.push((tok, vec));
    }

    let learned = tracker.commit_learned(&resolved, store)?;
    if learned > 0 {
        info!("Idle OOV worker learned {} new token vector(s) from disk", learned);
    }
    Ok(learned)
}

pub fn spawn_oov_idle_watcher(
    idx_path: Option<PathBuf>,
    bin_path: Option<PathBuf>,
    tracker: Arc<OovTracker>,
    store: Arc<RwLock<EmbeddingStore>>,
    last_activity: Arc<AtomicU64>,
    idle_secs: u64,
) {
    tokio::spawn(async move {
        let mut tick = interval(Duration::from_secs(60));
        loop {
            tick.tick().await;
            if let Err(e) = tracker.flush_pending() {
                warn!("Failed flushing pending OOV stats: {e}");
            }
            let (Some(ip), Some(bp)) = (&idx_path, &bin_path) else {
                continue;
            };
            if now_epoch_secs().saturating_sub(last_activity.load(Ordering::Relaxed)) < idle_secs {
                continue;
            }
            if tracker.eligible_candidates(1).is_empty() {
                continue;
            }
            let ip = ip.clone();
            let bp = bp.clone();
            let tracker_c = Arc::clone(&tracker);
            let store_c = Arc::clone(&store);
            let activity_c = Arc::clone(&last_activity);
            if let Err(e) = tokio::task::spawn_blocking(move || {
                run_oov_idle_cycle(&ip, &bp, &tracker_c, &store_c, &activity_c, idle_secs, 500)
            })
            .await
            {
                warn!("Idle OOV worker join error: {e}");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Deserialize)]
    struct GoldenOov {
        word: String,
        row_ids: Vec<u32>,
        vector: Vec<f32>,
    }

    #[test]
    fn test_disk_seek_oov_parity() {
        let idx_path = Path::new("../artifacts_runtime/fasttext/cc.vi.300.idx");
        let bin_path = Path::new("/home/tildy/Documents/Projects/NT120/NT120-fastText/embeddings/cc.vi.300.bin");
        if !idx_path.exists() || !bin_path.exists() {
            return;
        }
        let golden_raw = fs::read_to_string("../artifacts_runtime/fasttext/golden_oov.json").unwrap();
        let golden: Vec<GoldenOov> = serde_json::from_str(&golden_raw).unwrap();

        let index = FastTextDiskIndex::load(idx_path).expect("load index");
        let mut bin_file = File::open(bin_path).expect("open bin");

        let mut max_diff = 0.0_f32;
        for g in &golden {
            let row_ids = index.compute_row_ids(&g.word);
            assert_eq!(row_ids, g.row_ids, "row_ids mismatch for {:?}", g.word);
            let vec = index.lookup_vector(&mut bin_file, &g.word).expect("lookup");
            for i in 0..EMBEDDING_DIM {
                max_diff = max_diff.max((vec[i] - g.vector[i]).abs());
            }
        }
        assert!(max_diff < 1e-5, "disk-seek OOV max_diff={max_diff}");
    }

    #[test]
    fn test_oov_freq_cap_and_persistence() {
        let idx_path = Path::new("../artifacts_runtime/fasttext/cc.vi.300.idx");
        let bin_path = Path::new("/home/tildy/Documents/Projects/NT120/NT120-fastText/embeddings/cc.vi.300.bin");
        if !idx_path.exists() || !bin_path.exists() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let ft_dir = Path::new("../artifacts_runtime/fasttext");

        let (tracker, lt, lv) = OovTracker::init(tmp.path(), 2, 2).unwrap();
        let store = RwLock::new(EmbeddingStore::load(ft_dir, &lt, &lv).unwrap());

        // "khum" seen once (not eligible), "hok" and "zậy" and "siêu_cấp_vippro_999" seen twice -> cap=2 learns only 2
        tracker.record_comment_oov(&["khum".to_string()]);
        tracker.record_comment_oov(&["hok".to_string(), "zậy".to_string(), "siêu_cấp_vippro_999".to_string()]);
        tracker.record_comment_oov(&["hok".to_string(), "zậy".to_string(), "siêu_cấp_vippro_999".to_string()]);
        tracker.flush_pending().unwrap();

        let act = AtomicU64::new(0);
        let learned = run_oov_idle_cycle(idx_path, bin_path, &tracker, &store, &act, 0, 500).unwrap();
        assert_eq!(learned, 2);

        let st = tracker.stats(true);
        assert_eq!(st.learned_count, 2);
        assert_eq!(st.pending_total, 2); // "khum" (freq 1) + 1 remaining capped word

        // Reload from disk and verify persisted learned vectors exist
        let (_, lt2, lv2) = OovTracker::init(tmp.path(), 2, 2).unwrap();
        assert_eq!(lt2.len(), 2);
        assert_eq!(lv2.len(), 2 * EMBEDDING_DIM);
    }
}
