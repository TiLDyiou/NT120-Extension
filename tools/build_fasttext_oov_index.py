#!/usr/bin/env python3
"""Build compact binary index cc.vi.300.idx (~24 MB) for disk-seek OOV lookup without loading cc.vi.300.bin into RAM.

Run with NT120-fastText's venv (has fasttext-wheel for parity verification):
  /home/tildy/Documents/Projects/NT120/NT120-fastText/.venv/bin/python tools/build_fasttext_oov_index.py
"""

from __future__ import annotations

import bisect
import json
import struct
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_PATH = Path("/home/tildy/Documents/Projects/NT120/NT120-fastText/embeddings/cc.vi.300.bin")
OUT_DIR = REPO_ROOT / "artifacts_runtime" / "fasttext"
IDX_PATH = OUT_DIR / "cc.vi.300.idx"
GOLDEN_OOV_PATH = OUT_DIR / "golden_oov.json"

FASTTEXT_MAGIC = 793712314
FASTTEXT_VERSION = 12
IDX_MAGIC = b"FTIDX001"

FNV64_OFFSET = 0xCBF29CE484222325
FNV64_PRIME = 0x100000001B3
MASK64 = 0xFFFFFFFFFFFFFFFF


def fnv1a_64_bytes(data: bytes) -> int:
    h = FNV64_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV64_PRIME) & MASK64
    return 1 if h == 0 else h


def fasttext_subword_hash32(data: bytes) -> int:
    """Exact replica of fastText C++ Dictionary::hash (signed int8_t sign-extended to uint32_t)."""
    h = 2166136261
    for b in data:
        signed_b = b if b < 128 else b - 256
        h = ((h ^ (signed_b & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def read_c_string(f) -> bytes:
    buf = bytearray()
    while True:
        ch = f.read(1)
        if not ch:
            raise EOFError("Unexpected EOF reading dictionary entry")
        if ch == b"\x00":
            return bytes(buf)
        buf.extend(ch)


def build_index(bin_path: Path, idx_path: Path) -> dict:
    with bin_path.open("rb") as f:
        magic, version = struct.unpack("<ii", f.read(8))
        if magic != FASTTEXT_MAGIC:
            raise ValueError(f"Unexpected fastText magic {magic} != {FASTTEXT_MAGIC}")
        if version != FASTTEXT_VERSION:
            raise ValueError(f"Unexpected fastText version {version} != {FASTTEXT_VERSION}")

        args = struct.unpack("<12id", f.read(56))
        dim, ws, epoch, min_count, neg, word_ngrams, loss, model, bucket, minn, maxn, lr_update_rate, t = args
        print(
            f"Header: dim={dim}, model={model}, bucket={bucket}, minn={minn}, maxn={maxn}, version={version}"
        )

        size, nwords, nlabels, ntokens, pruneidx_size = struct.unpack("<iiiqq", f.read(28))
        print(f"Dict: size={size:,}, nwords={nwords:,}, nlabels={nlabels:,}, pruneidx_size={pruneidx_size:,}")

        entries: list[tuple[int, int]] = []
        seen_hashes: dict[int, bytes] = {}
        word_id = 0
        # Fast-read buffered chunks or entry by entry: size=2M is ~2 seconds in Python
        for _ in range(size):
            w_bytes = read_c_string(f)
            _count, entry_type = struct.unpack("<qb", f.read(9))
            if entry_type == 0:
                h64 = fnv1a_64_bytes(w_bytes)
                if h64 in seen_hashes:
                    raise RuntimeError(f"64-bit collision in fastText vocab: {seen_hashes[h64]!r} vs {w_bytes!r}")
                seen_hashes[h64] = w_bytes
                entries.append((h64, word_id))
                word_id += 1

        if word_id != nwords:
            raise ValueError(f"Word count mismatch: read {word_id} != nwords {nwords}")

        if pruneidx_size > 0:
            f.seek(pruneidx_size * 8, 1)

        (quant_input,) = struct.unpack("<B", f.read(1))
        if quant_input != 0:
            raise ValueError(f"Quantized fastText .bin (quant_input={quant_input}) is not supported")

        m, n = struct.unpack("<qq", f.read(16))
        if n != dim:
            raise ValueError(f"Matrix dim mismatch: {n} != {dim}")
        matrix_byte_offset = f.tell()
        input_matrix_bytes = m * n * 4
        actual_size = bin_path.stat().st_size
        if matrix_byte_offset + input_matrix_bytes > actual_size:
            raise ValueError(
                f"File too small: needed at least {matrix_byte_offset + input_matrix_bytes}, got {actual_size}"
            )
        # Verify optional output matrix (wo) follows input matrix cleanly
        if matrix_byte_offset + input_matrix_bytes < actual_size:
            f.seek(matrix_byte_offset + input_matrix_bytes)
            (quant_out,) = struct.unpack("<B", f.read(1))
            wo_m, wo_n = struct.unpack("<qq", f.read(16))
            print(f"Input matrix: {m:,}x{n}, Output matrix: {wo_m:,}x{wo_n} (quant={quant_out})")

    entries.sort(key=lambda item: item[0])

    idx_path.parent.mkdir(parents=True, exist_ok=True)
    with idx_path.open("wb") as out:
        header = struct.pack(
            "<8sIIIIIIQQ",
            IDX_MAGIC,
            dim,
            nwords,
            bucket,
            minn,
            maxn,
            0,
            matrix_byte_offset,
            len(entries),
        )
        assert len(header) == 48
        out.write(header)
        buf = bytearray(len(entries) * 12)
        for i, (h64, wid) in enumerate(entries):
            struct.pack_into("<QI", buf, i * 12, h64, wid)
        out.write(buf)

    print(f"[OK] Wrote {idx_path.name} ({idx_path.stat().st_size / 1e6:.2f} MB, {len(entries):,} entries)")
    return {
        "dim": dim,
        "nwords": nwords,
        "bucket": bucket,
        "minn": minn,
        "maxn": maxn,
        "matrix_byte_offset": matrix_byte_offset,
        "hashes": [h for h, _ in entries],
        "word_ids": [wid for _, wid in entries],
    }


def compute_subword_row_ids(
    token: str,
    meta: dict,
) -> list[int]:
    hashes = meta["hashes"]
    word_ids = meta["word_ids"]
    nwords = meta["nwords"]
    bucket = meta["bucket"]
    minn = meta["minn"]
    maxn = meta["maxn"]

    raw_bytes = token.encode("utf-8")
    h64 = fnv1a_64_bytes(raw_bytes)
    pos = bisect.bisect_left(hashes, h64)
    row_ids: list[int] = []
    if pos < len(hashes) and hashes[pos] == h64:
        row_ids.append(word_ids[pos])

    if token == "</s>":
        return row_ids

    wrapped = f"<{token}>"
    chars = list(wrapped)
    c_len = len(chars)
    for i in range(c_len):
        for n in range(1, maxn + 1):
            j = i + n
            if j > c_len:
                break
            if n >= minn and not (n == 1 and (i == 0 or j == c_len)):
                sub_bytes = "".join(chars[i:j]).encode("utf-8")
                sub_id = nwords + (fasttext_subword_hash32(sub_bytes) % bucket)
                row_ids.append(sub_id)
    return row_ids


def disk_get_word_vector(token: str, bin_file, meta: dict) -> np.ndarray:
    dim = meta["dim"]
    offset = meta["matrix_byte_offset"]
    row_ids = compute_subword_row_ids(token, meta)
    if not row_ids:
        return np.zeros(dim, dtype=np.float32)

    acc = np.zeros(dim, dtype=np.float32)
    row_bytes = dim * 4
    for rid in row_ids:
        bin_file.seek(offset + rid * row_bytes)
        vec = np.frombuffer(bin_file.read(row_bytes), dtype="<f4")
        acc += vec
    acc /= float(len(row_ids))
    return acc


def verify_and_write_golden(bin_path: Path, meta: dict, golden_path: Path) -> None:
    import fasttext

    test_words = [
        "tốt",
        "ngon",
        "đ.m",
        "vkl",
        "lừa",
        "teencode_chưa_từng_gặp_xyz",
        "siêu_cấp_vippro_999",
        "khum",
        "hok",
        "zậy",
        "đỉnh_cao_thật_sự",
        "😍",
        "😡",
        "=)))",
        "a",
        "ab",
        "abc",
        "nghiêng",
        "chết",
        "tuyệt_vời",
    ]

    print(f"Loading {bin_path.name} once to verify exact subword vector parity on {len(test_words)} words...")
    ft = fasttext.load_model(str(bin_path))

    max_diff = 0.0
    golden = []
    with bin_path.open("rb") as bin_file:
        for w in test_words:
            ft_vec = ft.get_word_vector(w).astype(np.float32)
            ft_subwords, ft_ids = ft.get_subwords(w)
            disk_ids = compute_subword_row_ids(w, meta)
            disk_vec = disk_get_word_vector(w, bin_file, meta)

            if list(ft_ids) != disk_ids:
                raise AssertionError(
                    f"Subword ID mismatch for {w!r}: fasttext={list(ft_ids)} vs disk={disk_ids} (subwords={ft_subwords})"
                )

            diff = float(np.max(np.abs(ft_vec - disk_vec)))
            max_diff = max(max_diff, diff)
            if diff >= 1e-5:
                raise AssertionError(f"Vector mismatch for {w!r}: max_abs_diff={diff}")

            golden.append({"word": w, "row_ids": disk_ids, "vector": [float(x) for x in disk_vec]})

    print(f"[PARITY] All {len(test_words)} words matched subword IDs 100% and vectors max_abs_diff = {max_diff:.2e}")
    golden_path.write_text(json.dumps(golden, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved {len(golden)} golden OOV vectors to {golden_path}")


def main() -> None:
    if not BIN_PATH.exists():
        raise FileNotFoundError(f"Missing fastText binary at {BIN_PATH}")
    meta = build_index(BIN_PATH, IDX_PATH)
    verify_and_write_golden(BIN_PATH, meta, GOLDEN_OOV_PATH)


if __name__ == "__main__":
    main()
