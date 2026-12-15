#!/usr/bin/env python3
"""Optional helper to quantize BamiBERT FP32 ONNX to INT8 for lower RAM & faster CPU inference.

Usage:
  /home/tildy/Documents/Projects/NT120/NT120-BaMiBERT/.venv/bin/python tools/quantize_bamibert_int8.py \
    --input models/exported_model_bamibert/model.onnx \
    --output models/exported_model_bamibert/model.int8.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize BamiBERT ONNX model dynamically to QInt8.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("models/exported_model_bamibert/model.onnx"),
        help="Input FP32 ONNX path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/exported_model_bamibert/model.int8.onnx"),
        help="Output INT8 ONNX path (will not overwrite FP32).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input ONNX not found: {args.input}")

    print(f"Quantizing {args.input} -> {args.output} (QInt8)...")
    quantize_dynamic(
        model_input=str(args.input),
        model_output=str(args.output),
        weight_type=QuantType.QInt8,
    )
    size_mb = args.output.stat().st_size / 1e6
    print(f"[OK] Wrote {args.output} ({size_mb:.1f} MB). Set BAMIBERT_MODEL_FILE={args.output.name} to use it.")


if __name__ == "__main__":
    main()
