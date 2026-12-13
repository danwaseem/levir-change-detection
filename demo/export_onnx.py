#!/usr/bin/env python3
"""Export the locked FC-EF checkpoint to ONNX for the in-browser demo.

Usage:
    python demo/export_onnx.py path/to/best_model.pt [-o demo/fc_ef.onnx]

The checkpoint saved by `run_experiment` holds model + optimizer + RNG state
(~5.9 MB). Only `model_state` is exported, so the ONNX file is ~1.9 MB.
Parity against the PyTorch forward pass is verified before the file is kept.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from levir_cd.models import build_model, count_parameters  # noqa: E402

TILE = 256


def load_weights(model: torch.nn.Module, ckpt_path: Path) -> dict:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = blob.get("model_state", blob) if isinstance(blob, dict) else blob
    model.load_state_dict(state)
    meta = {}
    if isinstance(blob, dict):
        meta = {
            "epoch": blob.get("epoch"),
            "val_f1": (blob.get("metrics") or {}).get("val_f1"),
            "loss": (blob.get("config") or {}).get("LOSS"),
            "seed": (blob.get("config") or {}).get("SEED"),
            "base": (blob.get("config") or {}).get("BASE_CHANNELS"),
        }
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", help="best_model.pt (omit to export random weights for a dry run)")
    ap.add_argument("-o", "--out", default=str(ROOT / "demo" / "fc_ef.onnx"))
    ap.add_argument("--base", type=int, default=16)
    args = ap.parse_args()

    model = build_model("unet", base_channels=args.base).eval()
    print(f"FC-EF (6-channel U-Net), base={args.base}, params={count_parameters(model):,}")

    if args.checkpoint:
        meta = load_weights(model, Path(args.checkpoint))
        print(f"loaded {args.checkpoint}: {meta}")
    else:
        print("NO CHECKPOINT GIVEN — exporting random weights (dry run only)")

    dummy = torch.zeros(1, 6, TILE, TILE)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (dummy,), str(out),
        input_names=["tile"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )

    # Parity check: ONNX Runtime vs PyTorch on random input.
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    probe = rng.random((1, 6, TILE, TILE), dtype=np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(probe)).numpy()
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(
        None, {"tile": probe}
    )[0]
    delta = float(np.abs(ref - got).max())
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")
    print(f"max |torch - onnxruntime| = {delta:.3e}")
    if delta > 1e-4:
        print("PARITY FAILED", file=sys.stderr)
        return 1
    print("parity OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
