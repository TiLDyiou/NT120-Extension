#!/usr/bin/env python3
"""Export NT120-TFIDF sklearn pipeline to a zero-copy binary bundle shared by Rust server and Chrome extension.

Run with NT120-TFIDF's venv (Python 3.14 + scikit-learn 1.9.1):
  PYTHONPATH=/home/tildy/Documents/Projects/NT120/NT120-TFIDF \
    /home/tildy/Documents/Projects/NT120/NT120-TFIDF/.venv/bin/python \
    tools/export_tfidf_browser.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TFIDF_REPO = Path("/home/tildy/Documents/Projects/NT120/NT120-TFIDF")
MODEL_PATH = REPO_ROOT / "models" / "exported_model_tfidf" / "model_pipeline.joblib"
OUT_DIR = REPO_ROOT / "artifacts_runtime" / "tfidf"
GOLDEN_PATH = OUT_DIR / "golden_tfidf.json"
CHALLENGE_CSV = TFIDF_REPO / "challenge_data" / "challenge.csv"
EXPECTED_SHA256 = "2846420c6d59e33c857b068fdf1412578d8097c1f966131fd90ce6e4ed1c4fce"

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_64(text: str) -> int:
    h = FNV_OFFSET
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * FNV_PRIME) & MASK64
    return 1 if h == 0 else h


def next_pow2_slots(count: int, max_load: float = 0.65) -> int:
    slots = 1
    while count / slots > max_load:
        slots <<= 1
    return slots


def build_hash_table(
    vocab: dict[str, int],
    idf: np.ndarray,
    full_to_selected: dict[int, int],
    col_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    slots = next_pow2_slots(len(vocab))
    mask = slots - 1
    hash_lo = np.zeros(slots, dtype=np.uint32)
    hash_hi = np.zeros(slots, dtype=np.uint32)
    out_idf = np.zeros(slots, dtype=np.float32)
    feat_idx = np.full(slots, -1, dtype=np.int32)

    seen_hashes: dict[int, str] = {}
    for term, local_idx in vocab.items():
        h = fnv1a_64(term)
        if h in seen_hashes:
            raise RuntimeError(f"64-bit FNV-1a collision: {seen_hashes[h]!r} vs {term!r}")
        seen_hashes[h] = term

        lo = h & 0xFFFFFFFF
        hi = (h >> 32) & 0xFFFFFFFF
        pos = lo & mask
        while hash_lo[pos] != 0 or hash_hi[pos] != 0:
            pos = (pos + 1) & mask

        hash_lo[pos] = lo
        hash_hi[pos] = hi
        out_idf[pos] = np.float32(idf[local_idx])
        feat_idx[pos] = np.int32(full_to_selected.get(col_offset + local_idx, -1))

    return hash_lo, hash_hi, out_idf, feat_idx


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lookup_slot(
    term: str,
    hash_lo: np.ndarray,
    hash_hi: np.ndarray,
) -> int:
    h = fnv1a_64(term)
    lo = h & 0xFFFFFFFF
    hi = (h >> 32) & 0xFFFFFFFF
    mask = len(hash_lo) - 1
    pos = lo & mask
    while True:
        slo = int(hash_lo[pos])
        shi = int(hash_hi[pos])
        if slo == 0 and shi == 0:
            return -1
        if slo == lo and shi == hi:
            return pos
        pos = (pos + 1) & mask


def simulate_binary_predict(
    texts: list[str],
    cleaner_cls,
    word_tokenizer,
    w_tables,
    c_tables,
    weights_f16: np.ndarray,
    meta: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w_lo, w_hi, w_idf, w_feat = w_tables
    c_lo, c_hi, c_idf, c_feat = c_tables
    weights_f32 = weights_f16.astype(np.float32)

    sent_biases = np.array(meta["sent_biases"], dtype=np.float64)
    sent_a = np.array(meta["sent_platt_a"], dtype=np.float64)
    sent_b = np.array(meta["sent_platt_b"], dtype=np.float64)
    tox_biases = np.array(meta["tox_biases"], dtype=np.float64)
    tox_a = np.array(meta["tox_platt_a"], dtype=np.float64)
    tox_b = np.array(meta["tox_platt_b"], dtype=np.float64)
    tox_tau = np.array(meta["tox_thresholds"], dtype=np.float64)

    n = len(texts)
    out_sent_p = np.zeros((n, 3), dtype=np.float64)
    out_tox_p = np.zeros((n, 4), dtype=np.float64)
    out_preds = np.zeros((n, 2), dtype=np.int64)

    for idx, raw in enumerate(texts):
        cleaned = cleaner_cls.clean_text(raw)
        if not cleaned:
            cleaned = "<empty_comment>"

        # Word n-grams (1, 2)
        words = word_tokenizer(cleaned)
        word_counts: dict[int, int] = {}
        n_words = len(words)
        for i in range(n_words):
            slot = lookup_slot(words[i], w_lo, w_hi)
            if slot != -1:
                word_counts[slot] = word_counts.get(slot, 0) + 1
            if i + 1 < n_words:
                bg = f"{words[i]} {words[i + 1]}"
                slot2 = lookup_slot(bg, w_lo, w_hi)
                if slot2 != -1:
                    word_counts[slot2] = word_counts.get(slot2, 0) + 1

        w_norm_sq = 0.0
        w_vals: list[tuple[int, float]] = []
        for slot, cnt in word_counts.items():
            v = (1.0 + math.log(cnt)) * float(w_idf[slot])
            w_norm_sq += v * v
            fidx = int(w_feat[slot])
            if fidx >= 0:
                w_vals.append((fidx, v))

        # Char n-grams (2, 5) on Unicode code points
        char_counts: dict[int, int] = {}
        clen = len(cleaned)
        for ng in range(2, 6):
            if clen < ng:
                break
            for i in range(clen - ng + 1):
                slot = lookup_slot(cleaned[i : i + ng], c_lo, c_hi)
                if slot != -1:
                    char_counts[slot] = char_counts.get(slot, 0) + 1

        c_norm_sq = 0.0
        c_vals: list[tuple[int, float]] = []
        for slot, cnt in char_counts.items():
            v = (1.0 + math.log(cnt)) * float(c_idf[slot])
            c_norm_sq += v * v
            fidx = int(c_feat[slot])
            if fidx >= 0:
                c_vals.append((fidx, v))

        acc = np.zeros(35, dtype=np.float64)
        if w_norm_sq > 0.0:
            inv_w = 1.0 / math.sqrt(w_norm_sq)
            for fidx, v in w_vals:
                acc += (v * inv_w) * weights_f32[fidx]
        if c_norm_sq > 0.0:
            inv_c = 1.0 / math.sqrt(c_norm_sq)
            for fidx, v in c_vals:
                acc += (v * inv_c) * weights_f32[fidx]

        # 5-fold Platt scaling: Sentiment (3 classes)
        sp_sum = np.zeros(3, dtype=np.float64)
        for f in range(5):
            raw_p = np.zeros(3, dtype=np.float64)
            for c in range(3):
                df = acc[f * 3 + c] + sent_biases[f, c]
                z = sent_a[f, c] * df + sent_b[f, c]
                raw_p[c] = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, z))))
            s = raw_p.sum()
            sp_sum += raw_p / s if s > 0.0 else (1.0 / 3.0)
        sp = sp_sum / 5.0

        # 5-fold Platt scaling: Toxicity (4 classes)
        tp_sum = np.zeros(4, dtype=np.float64)
        for f in range(5):
            raw_p = np.zeros(4, dtype=np.float64)
            for c in range(4):
                df = acc[15 + f * 4 + c] + tox_biases[f, c]
                z = tox_a[f, c] * df + tox_b[f, c]
                raw_p[c] = 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, z))))
            s = raw_p.sum()
            tp_sum += raw_p / s if s > 0.0 else 0.25
        tp = tp_sum / 5.0

        out_sent_p[idx] = sp
        out_tox_p[idx] = tp
        out_preds[idx, 0] = int(np.argmax(sp)) - 1
        out_preds[idx, 1] = int(np.argmax(tp * tox_tau))

    return out_preds, out_sent_p, out_tox_p


def main() -> None:
    if str(TFIDF_REPO) not in sys.path:
        sys.path.insert(0, str(TFIDF_REPO))

    # Avoid creating logs/training.log inside workspace cwd
    orig_cwd = os.getcwd()
    os.chdir(tempfile.gettempdir())
    try:
        from src.step2_train_pipeline import MinimalVietnameseCleaner, social_word_tokenizer

        actual_sha = sha256_file(MODEL_PATH)
        assert actual_sha == EXPECTED_SHA256, f"SHA-256 mismatch: {actual_sha}"
        print(f"[OK] Verified joblib SHA-256: {actual_sha}")

        pipe = joblib.load(MODEL_PATH)
    finally:
        os.chdir(orig_cwd)

    extractor = pipe.named_steps["tfidf_pareto"]
    clf = pipe.named_steps["classifier"]

    word_vec = extractor.union_vectorizer_.transformer_list[0][1]
    char_vec = extractor.union_vectorizer_.transformer_list[1][1]
    selected_indices = np.asarray(extractor.selected_indices_, dtype=np.int64)
    v_word = len(word_vec.vocabulary_)
    v_char = len(char_vec.vocabulary_)
    num_selected = len(selected_indices)

    print(f"Vocab: word={v_word:,}, char={v_char:,}, selected={num_selected:,}")

    full_to_selected = {int(full_col): int(sel_idx) for sel_idx, full_col in enumerate(selected_indices)}
    w_tables = build_hash_table(word_vec.vocabulary_, word_vec.idf_, full_to_selected, col_offset=0)
    c_tables = build_hash_table(char_vec.vocabulary_, char_vec.idf_, full_to_selected, col_offset=v_word)

    # Extract 5-fold LinearSVC + Platt parameters
    sent_cal = clf.sent_clf_.calibrated_classifiers_
    tox_cal = clf.tox_clf_.calibrated_classifiers_
    assert len(sent_cal) == 5 and len(tox_cal) == 5

    weights_f32 = np.zeros((num_selected, 35), dtype=np.float32)
    sent_biases = []
    sent_a = []
    sent_b = []
    for f, cc in enumerate(sent_cal):
        coef = np.asarray(cc.estimator.coef_, dtype=np.float32)  # (3, num_selected)
        intercept = np.asarray(cc.estimator.intercept_, dtype=np.float64)
        assert coef.shape == (3, num_selected)
        for c in range(3):
            weights_f32[:, f * 3 + c] = coef[c]
        sent_biases.append(intercept.tolist())
        sent_a.append([float(cal.a_) for cal in cc.calibrators])
        sent_b.append([float(cal.b_) for cal in cc.calibrators])

    tox_biases = []
    tox_a = []
    tox_b = []
    for f, cc in enumerate(tox_cal):
        coef = np.asarray(cc.estimator.coef_, dtype=np.float32)  # (4, num_selected)
        intercept = np.asarray(cc.estimator.intercept_, dtype=np.float64)
        assert coef.shape == (4, num_selected)
        for c in range(4):
            weights_f32[:, 15 + f * 4 + c] = coef[c]
        tox_biases.append(intercept.tolist())
        tox_a.append([float(cal.a_) for cal in cc.calibrators])
        tox_b.append([float(cal.b_) for cal in cc.calibrators])

    weights_f16 = weights_f32.astype(np.float16)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vocab_path = OUT_DIR / "tfidf_vocab.bin"
    weights_path = OUT_DIR / "tfidf_weights.bin"
    meta_path = OUT_DIR / "tfidf_meta.json"

    with vocab_path.open("wb") as f:
        for arr in (*w_tables, *c_tables):
            f.write(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())

    with weights_path.open("wb") as f:
        f.write(weights_f16.astype("<f2", copy=False).tobytes())

    meta = {
        "version": "nt120-tfidf-v1",
        "source_sha256": EXPECTED_SHA256,
        "vocab_sha256": sha256_file(vocab_path),
        "weights_sha256": sha256_file(weights_path),
        "vocab_bytes": vocab_path.stat().st_size,
        "weights_bytes": weights_path.stat().st_size,
        "word_slots": int(len(w_tables[0])),
        "char_slots": int(len(c_tables[0])),
        "num_selected": int(num_selected),
        "num_folds": 5,
        "sent_biases": sent_biases,
        "sent_platt_a": sent_a,
        "sent_platt_b": sent_b,
        "tox_biases": tox_biases,
        "tox_platt_a": tox_a,
        "tox_platt_b": tox_b,
        "tox_thresholds": [float(x) for x in clf.tox_thresholds],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[OK] Wrote {vocab_path.name} ({vocab_path.stat().st_size / 1e6:.2f} MB) + "
        f"{weights_path.name} ({weights_path.stat().st_size / 1e6:.2f} MB)"
    )

    # Verify parity on blind test set + edge cases
    edge_cases = [
        "",
        "   ",
        "https://example.com/abc <b>hello</b> 12:30 2026-12-15",
        "Sản phẩm dùng rất tốt, giao hàng nhanh 😍😍😍",
        "Đồ ngu, cút đi 😡😡",
        "Hôm nay trời mưa",
        "đ.m thằng chó này lừa đảo vkl",
        "Shop làm ăn chán quá, giao thiếu hàng 😒",
        "Mày chết đi cho sạch đất, tao giết cả nhà mày",
        "bình thường thôi k có gì đặc biệt =)))",
    ]
    sample_texts = list(edge_cases)
    if CHALLENGE_CSV.exists():
        import pandas as pd

        df = pd.read_csv(CHALLENGE_CSV, encoding="utf-8-sig")
        chal_texts = df["Comment"].fillna("").astype(str).tolist()
        print(f"Verifying parity against sklearn on {len(chal_texts):,} challenge rows + {len(edge_cases)} edge cases...")
        all_texts = edge_cases + chal_texts
    else:
        all_texts = sample_texts

    sk_preds = pipe.predict(all_texts)
    sk_sp, sk_tp = pipe.predict_proba(all_texts)
    bin_preds, bin_sp, bin_tp = simulate_binary_predict(
        all_texts, MinimalVietnameseCleaner, social_word_tokenizer, w_tables, c_tables, weights_f16, meta
    )

    sent_match = float((sk_preds[:, 0] == bin_preds[:, 0]).mean()) * 100.0
    tox_match = float((sk_preds[:, 1] == bin_preds[:, 1]).mean()) * 100.0
    max_sp_diff = float(np.max(np.abs(sk_sp - bin_sp)))
    max_tp_diff = float(np.max(np.abs(sk_tp - bin_tp)))

    print(
        f"[PARITY] Sentiment label match: {sent_match:.4f}% | "
        f"Toxicity label match: {tox_match:.4f}% | "
        f"max |Δp_sent|={max_sp_diff:.6f}, max |Δp_tox|={max_tp_diff:.6f}"
    )

    assert sent_match >= 99.9 and tox_match >= 99.9, "Parity below 99.9% threshold!"
    assert max_sp_diff < 1e-3 and max_tp_diff < 1e-3, "Probability diff exceeded 1e-3!"

    # Save golden test vectors (edge cases + 40 diverse challenge samples)
    golden_indices = list(range(len(edge_cases)))
    if len(all_texts) > len(edge_cases):
        step = max(1, (len(all_texts) - len(edge_cases)) // 40)
        golden_indices.extend(range(len(edge_cases), len(all_texts), step))
        golden_indices = golden_indices[:50]

    golden = []
    for i in golden_indices:
        golden.append(
            {
                "text": all_texts[i],
                "sentiment": int(bin_preds[i, 0]),
                "toxicity": int(bin_preds[i, 1]),
                "sentiment_proba": [round(float(x), 6) for x in bin_sp[i]],
                "toxicity_proba": [round(float(x), 6) for x in bin_tp[i]],
            }
        )
    GOLDEN_PATH.write_text(json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {len(golden)} golden vectors to {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
