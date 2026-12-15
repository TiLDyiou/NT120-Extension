#!/usr/bin/env python3
"""Generate BamiBERT golden test vectors using models/exported_model_bamibert/model.onnx.

Run with NT120-BaMiBERT's venv:
  /home/tildy/Documents/Projects/NT120/NT120-BaMiBERT/.venv/bin/python tools/export_bamibert_golden.py
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
BAMIBERT_DIR = REPO_ROOT / "models" / "exported_model_bamibert"
OUT_PATH = REPO_ROOT / "artifacts_runtime" / "bamibert_golden.json"

ZERO_WIDTH_RE = re.compile(r"[\u200B\u200C\u200D\u200E\u200F\uFEFF]")
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MULTI_SPACE_RE = re.compile(r"[^\S\r\n]+")


def clean_bamibert_text(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = ZERO_WIDTH_RE.sub("", t)
    t = "".join(
        ch for ch in t
        if not (unicodedata.category(ch).startswith("C") and ch not in ("\n", "\t", "\r"))
    )
    t = HTML_TAG_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = MULTI_SPACE_RE.sub(" ", t)
    return t.strip()


def main() -> None:
    meta = json.loads((BAMIBERT_DIR / "metadata.json").read_text(encoding="utf-8"))
    max_length = int(meta.get("max_length", 256))

    tok = Tokenizer.from_file(str(BAMIBERT_DIR / "tokenizer.json"))
    tok.enable_truncation(max_length=max_length)
    pad_id = tok.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 1
    tok.enable_padding(pad_id=pad_id, pad_token="<pad>")

    sess = ort.InferenceSession(str(BAMIBERT_DIR / "model.onnx"), providers=["CPUExecutionProvider"])

    sample_texts = [
        "",
        "https://example.com/abc <b>hello</b> \u200b",
        "Sản phẩm dùng rất tốt, giao hàng nhanh 😍😍😍",
        "Đồ ngu, cút đi 😡😡",
        "Hôm nay trời mưa",
        "đ.m thằng chó này lừa đảo vkl",
        "Shop làm ăn chán quá, giao thiếu hàng 😒",
        "Mày chết đi cho sạch đất, tao giết cả nhà mày",
        "bình thường thôi k có gì đặc biệt =)))",
        "Bình luận này hơi dài một chút để kiểm tra cắt chuỗi và padding động trong cùng một mini-batch. " * 6,
    ]

    cleaned = [clean_bamibert_text(t) for t in sample_texts]

    # Run in mini-batches of 4 (dynamic padding) to match production behavior
    all_sent = []
    all_tox = []
    for start in range(0, len(cleaned), 4):
        batch = cleaned[start : start + 4]
        encs = tok.encode_batch(batch, add_special_tokens=True)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        sp, tp = sess.run(
            ["sentiment_probs", "toxicity_probs"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        all_sent.append(sp)
        all_tox.append(tp)

    sent_probs = np.vstack(all_sent)
    tox_probs = np.vstack(all_tox)

    golden = []
    for i, raw in enumerate(sample_texts):
        s_lbl = int(np.argmax(sent_probs[i])) - 1
        t_lbl = int(np.argmax(tox_probs[i]))
        golden.append(
            {
                "text": raw,
                "sentiment": s_lbl,
                "toxicity": t_lbl,
                "sentiment_proba": [round(float(x), 6) for x in sent_probs[i]],
                "toxicity_proba": [round(float(x), 6) for x in tox_probs[i]],
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {len(golden)} BamiBERT golden vectors to {OUT_PATH} (pad_id={pad_id})")


if __name__ == "__main__":
    main()
