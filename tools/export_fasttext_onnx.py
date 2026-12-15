#!/usr/bin/env python3
"""Export NT120-fastText ParallelNet body to ONNX + raw embeddings.bin + golden test vectors.

Run with NT120-BaMiBERT's venv (has torch + onnx + onnxruntime):
  PYTHONPATH=/home/tildy/Documents/Projects/NT120/NT120-fastText \
    /home/tildy/Documents/Projects/NT120/NT120-BaMiBERT/.venv/bin/python \
    tools/export_fasttext_onnx.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
FASTTEXT_REPO = Path("/home/tildy/Documents/Projects/NT120/NT120-fastText")
SRC_MODEL_DIR = REPO_ROOT / "models" / "exported_model_fasttext"
OUT_DIR = REPO_ROOT / "artifacts_runtime" / "fasttext"


class ParallelNetBody(nn.Module):
    """ParallelNet inference body taking pre-looked-up embeddings (B, L, 300) and actual_len (B,)."""

    def __init__(self, orig_model: nn.Module) -> None:
        super().__init__()
        self.dense300 = orig_model.dense300
        self.gru = orig_model.gru
        self.conv2 = orig_model.conv2
        self.conv3 = orig_model.conv3
        self.fc_shared = orig_model.fc_shared
        self.head_sent = orig_model.head_sent
        self.head_tox = orig_model.head_tox

    def forward(self, x: torch.Tensor, actual_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        mask = positions < actual_len.unsqueeze(1)
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)

        if self.dense300 is not None:
            x = self.dense300(x)

        # pack_padded_sequence -> GRU -> pad_packed_sequence
        packed = nn.utils.rnn.pack_padded_sequence(
            x, actual_len.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        h_rnn, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len
        )

        # Multi-kernel Conv1D with strict pre/post masking
        x_masked = (x * mask_f).transpose(1, 2)
        h_cnn2 = F.relu(self.conv2(F.pad(x_masked, (0, 1)))).transpose(1, 2) * mask_f
        h_cnn3 = F.relu(self.conv3(x_masked)).transpose(1, 2) * mask_f

        h_seq = torch.cat([h_rnn, h_cnn2, h_cnn3], dim=-1)

        h_for_max = h_seq.masked_fill(~mask.unsqueeze(-1), -1e9)
        h_max = h_for_max.max(dim=1).values
        denom = actual_len.unsqueeze(-1).clamp(min=1).to(dtype=h_seq.dtype)
        h_avg = (h_seq * mask_f).sum(dim=1) / denom
        pooled = torch.cat([h_max, h_avg], dim=-1)

        feat = F.relu(self.fc_shared(pooled))
        return self.head_sent(feat), self.head_tox(feat)


class ParallelNetBodyOnnxSafe(nn.Module):
    """ONNX-safe ParallelNet body using explicit per-direction GRU with masked sequence reversal."""

    def __init__(self, orig_model: nn.Module) -> None:
        super().__init__()
        self.dense300 = orig_model.dense300
        self.conv2 = orig_model.conv2
        self.conv3 = orig_model.conv3
        self.fc_shared = orig_model.fc_shared
        self.head_sent = orig_model.head_sent
        self.head_tox = orig_model.head_tox

        h = orig_model.hidden_units
        self.gru_fwd = nn.GRU(300, h, batch_first=True, bidirectional=False)
        self.gru_rev = nn.GRU(300, h, batch_first=True, bidirectional=False)

        with torch.no_grad():
            self.gru_fwd.weight_ih_l0.copy_(orig_model.gru.weight_ih_l0)
            self.gru_fwd.weight_hh_l0.copy_(orig_model.gru.weight_hh_l0)
            self.gru_fwd.bias_ih_l0.copy_(orig_model.gru.bias_ih_l0)
            self.gru_fwd.bias_hh_l0.copy_(orig_model.gru.bias_hh_l0)

            self.gru_rev.weight_ih_l0.copy_(orig_model.gru.weight_ih_l0_reverse)
            self.gru_rev.weight_hh_l0.copy_(orig_model.gru.weight_hh_l0_reverse)
            self.gru_rev.bias_ih_l0.copy_(orig_model.gru.bias_ih_l0_reverse)
            self.gru_rev.bias_hh_l0.copy_(orig_model.gru.bias_hh_l0_reverse)

    def forward(self, x: torch.Tensor, actual_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.shape[1]
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        mask = positions < actual_len.unsqueeze(1)
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)

        if self.dense300 is not None:
            x = self.dense300(x)

        x_valid = x * mask_f

        # Forward GRU: steps 0..L-1 depend only on past steps; mask out padding positions.
        h_fwd, _ = self.gru_fwd(x_valid)
        h_fwd = h_fwd * mask_f

        # Reverse GRU: shift valid tokens [0..actual_len-1] reversed into [L-actual_len..L-1]
        #Wait: in pack_padded, reverse GRU starts at actual_len-1 with h_0 = 0!
        #If we gather/scatter or reverse with zero-padding, remember non-zero biases in GRU update even on zero inputs!
        #Instead, gather reversed valid sequence at start (0..actual_len-1) followed by zeros, run gru_rev, then scatter/gather back!
        #rev_idx[b, t] = actual_len[b] - 1 - t (clamped >= 0; valid where t < actual_len[b])
        rev_pos = (actual_len.unsqueeze(1) - 1 - positions).clamp(min=0)
        x_rev_packed = torch.gather(x_valid, 1, rev_pos.unsqueeze(-1).expand(-1, -1, x.shape[2]))
        x_rev_packed = x_rev_packed * mask_f
        h_rev_packed, _ = self.gru_rev(x_rev_packed)
        # h_rev_packed[b, t] corresponds to original position (actual_len[b] - 1 - t) for t < actual_len[b].
        # For original pos p < actual_len[b], its index in h_rev_packed is t = actual_len[b] - 1 - p = rev_pos[b, p]!
        h_rev = torch.gather(h_rev_packed, 1, rev_pos.unsqueeze(-1).expand(-1, -1, h_rev_packed.shape[2]))
        h_rev = h_rev * mask_f

        h_rnn = torch.cat([h_fwd, h_rev], dim=-1)

        x_masked = x_valid.transpose(1, 2)
        h_cnn2 = F.relu(self.conv2(F.pad(x_masked, (0, 1)))).transpose(1, 2) * mask_f
        h_cnn3 = F.relu(self.conv3(x_masked)).transpose(1, 2) * mask_f

        h_seq = torch.cat([h_rnn, h_cnn2, h_cnn3], dim=-1)

        h_for_max = h_seq.masked_fill(~mask.unsqueeze(-1), -1e9)
        h_max = h_for_max.max(dim=1).values
        denom = actual_len.unsqueeze(-1).clamp(min=1).to(dtype=h_seq.dtype)
        h_avg = (h_seq * mask_f).sum(dim=1) / denom
        pooled = torch.cat([h_max, h_avg], dim=-1)

        feat = F.relu(self.fc_shared(pooled))
        return self.head_sent(feat), self.head_tox(feat)


def main() -> None:
    if str(FASTTEXT_REPO) not in sys.path:
        sys.path.insert(0, str(FASTTEXT_REPO))

    from src_v2.final_train import load_final_seed_model
    from src_v2.predict import DynamicPredictor, NT120Predictor, ZeroFallbackOOVProvider

    device = torch.device("cpu")
    models, cfg_data, token_to_id = load_final_seed_model(SRC_MODEL_DIR, device)
    assert len(models) == 1, "Expected single multi-task ParallelNet"
    orig_model = models[0]
    orig_model.eval()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Save embeddings.bin (float32 little-endian) + copy config.json & token_to_id.json
    emb = orig_model.embedding.weight.detach().cpu().numpy().astype("<f4", copy=True)
    emb[0, :] = 0.0
    emb_path = OUT_DIR / "embeddings.bin"
    emb.tofile(emb_path)
    shutil.copy2(SRC_MODEL_DIR / "config.json", OUT_DIR / "config.json")
    shutil.copy2(SRC_MODEL_DIR / "token_to_id.json", OUT_DIR / "token_to_id.json")
    print(f"[OK] Saved embeddings.bin {emb.shape} ({emb_path.stat().st_size / 1e6:.2f} MB)")

    # 2. Export ONNX-safe ParallelNet body & verify exact parity with original pack_padded_sequence model
    body_safe = ParallelNetBodyOnnxSafe(orig_model).eval()
    onnx_path = OUT_DIR / "parallel_net.onnx"

    dummy_x = torch.randn((3, 12, 300), dtype=torch.float32)
    dummy_len = torch.tensor([1, 12, 5], dtype=torch.int64)

    with torch.no_grad():
        torch.onnx.export(
            body_safe,
            (dummy_x, dummy_len),
            str(onnx_path),
            input_names=["x", "actual_len"],
            output_names=["logits_sent", "logits_tox"],
            dynamic_axes={
                "x": {0: "batch", 1: "seq_len"},
                "actual_len": {0: "batch"},
                "logits_sent": {0: "batch"},
                "logits_tox": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print(f"[OK] Exported & checked {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB)")

    # 3. Verify ONNX Runtime parity against original PyTorch ParallelNet across variable shapes
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_logit_diff = 0.0
    for batch_n, max_seq, lens in [
        (1, 1, [1]),
        (1, 54, [1]),
        (1, 54, [54]),
        (4, 20, [1, 20, 7, 3]),
        (8, 54, [54, 1, 12, 33, 2, 54, 8, 19]),
    ]:
        ids = torch.from_numpy(rng.integers(1, emb.shape[0], size=(batch_n, max_seq), dtype=np.int64))
        len_t = torch.tensor(lens, dtype=torch.int64)
        for r, l in enumerate(lens):
            ids[r, l:] = 0
        with torch.no_grad():
            pt_out = orig_model(ids, len_t)
            x_np = orig_model.embedding(ids).numpy().astype(np.float32)
        ort_s, ort_t = sess.run(["logits_sent", "logits_tox"], {"x": x_np, "actual_len": np.array(lens, dtype=np.int64)})
        d_s = float(np.max(np.abs(pt_out["sentiment"].numpy() - ort_s)))
        d_t = float(np.max(np.abs(pt_out["toxicity"].numpy() - ort_t)))
        max_logit_diff = max(max_logit_diff, d_s, d_t)

    print(f"[PARITY] Variable-shape logits max_abs_diff = {max_logit_diff:.2e}")
    assert max_logit_diff < 1e-4, f"Logits diff too high: {max_logit_diff}"

    # 4. Generate 30 golden samples (Zero-OOV) and verify end-to-end ONNX vs PyTorch NT120Predictor
    sample_texts = [
        "",
        "   ",
        "https://example.com/abc xem ngay www.test.vn",
        "Sản phẩm dùng rất tốt, giao hàng nhanh 😍😍😍",
        "Đồ ngu, cút đi 😡😡",
        "Hôm nay trời mưa",
        "đ.m thằng chó này lừa đảo vkl",
        "Shop làm ăn chán quá, giao thiếu hàng 😒",
        "Mày chết đi cho sạch đất, tao giết cả nhà mày",
        "bình thường thôi k có gì đặc biệt =)))",
        "Quá tuyệt vời luôn shop ơi, ủng hộ 5 sao!!!",
        "Hàng như rác, phí tiền mua bực vào người",
        "Nói chuyện mất dạy thế, cút mẹ mày đi",
        "Ờ ổn",
        "hihi <3",
        "...!!!???",
        "Tạm được nhưng đóng gói hơi sơ sài một chút",
        "Không ra cái thể thống gì, thằng admin óc chó",
        "Mình mới mua hôm qua, dùng khá mượt mà ổn định",
        "Lũ súc vật biến khỏi xã hội này đi",
        "Giao hàng siêu nhanh luôn á mọi người ơi",
        "Chất lượng tệ hại, đừng ai mua chỗ này nhé",
        "Chúc bạn một ngày mới thật nhiều niềm vui",
        "Bọn lừa đảo trắng trợn không biết nhục",
        "Xem video mà cười xỉu luôn á trời =)))))",
        "Nói chung là bình thường, giá hợp lý với chất lượng",
        "Câm mồm lại đi đồ vô học",
        "từ_lạ_siêu_hiếm_xyz123 cũng bình thường thôi",
        "Một hai ba bốn năm sáu bảy tám chín mười " * 7,
        "Đẹp xuất sắc, không chê vào đâu được!",
    ]

    predictor = NT120Predictor(
        DynamicPredictor(
            models=[orig_model],
            token_to_id=token_to_id,
            max_len=int(cfg_data["max_len_full"]),
            oov_provider=ZeroFallbackOOVProvider(),
            device=device,
            clone_models=False,
        ),
        t_sent=float(cfg_data["t_bar_sent"]),
        t_tox=float(cfg_data["t_bar_tox"]),
        tau_k=np.asarray(cfg_data["tau_k"], dtype=np.float64),
    )

    pt_sent_p, pt_tox_p = predictor.predict_proba(sample_texts, batch_size=64)
    pt_preds = predictor.predict(sample_texts, batch_size=64)

    # Also verify through ONNX session directly with dynamic seq_len
    from src_v2.data_prep import clean_text, tokenize
    max_len = int(cfg_data["max_len_full"])
    t_sent = float(cfg_data["t_bar_sent"])
    t_tox = float(cfg_data["t_bar_tox"])
    tau_k = np.asarray(cfg_data["tau_k"], dtype=np.float64)

    token_lists = [tokenize(clean_text(t))[:max_len] for t in sample_texts]
    actual_lens = np.array([max(1, len(toks)) for toks in token_lists], dtype=np.int64)
    batch_seq = int(actual_lens.max())
    x_batch = np.zeros((len(sample_texts), batch_seq, 300), dtype=np.float32)
    for r, toks in enumerate(token_lists):
        for c, tok in enumerate(toks):
            tid = token_to_id.get(tok)
            if tid is not None:
                x_batch[r, c] = emb[tid]

    ort_ls, ort_lt = sess.run(["logits_sent", "logits_tox"], {"x": x_batch, "actual_len": actual_lens})
    ort_sp = torch.softmax(torch.from_numpy(ort_ls / t_sent), dim=-1).numpy()
    ort_tp = torch.softmax(torch.from_numpy(ort_lt / t_tox), dim=-1).numpy()
    ort_s_lbl = np.argmax(ort_sp, axis=1) - 1
    ort_t_lbl = np.argmax(ort_tp * tau_k.reshape(1, -1), axis=1)

    assert np.array_equal(pt_preds[:, 0], ort_s_lbl), "Sentiment label mismatch!"
    assert np.array_equal(pt_preds[:, 1], ort_t_lbl), "Toxicity label mismatch!"
    max_p_diff = max(float(np.max(np.abs(pt_sent_p - ort_sp))), float(np.max(np.abs(pt_tox_p - ort_tp))))
    print(f"[PARITY] End-to-end 30 golden samples: 100% label match, max |Δp| = {max_p_diff:.2e}")
    assert max_p_diff < 1e-4

    golden = []
    for i, txt in enumerate(sample_texts):
        golden.append(
            {
                "text": txt,
                "sentiment": int(pt_preds[i, 0]),
                "toxicity": int(pt_preds[i, 1]),
                "sentiment_proba": [round(float(x), 6) for x in pt_sent_p[i]],
                "toxicity_proba": [round(float(x), 6) for x in pt_tox_p[i]],
            }
        )
    golden_path = OUT_DIR / "golden_fasttext.json"
    golden_path.write_text(json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {len(golden)} golden vectors to {golden_path}")


if __name__ == "__main__":
    main()
