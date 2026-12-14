"""Re-score a saved FC-EF checkpoint on the LEVIR-CD VALIDATION split. Read-only.

For the cross-member reproduction check. It never reads the test split, writes
no file unless --out is given, and changes no checkpoint or result.

    PYTHONPATH=src python scripts/rescore_val_checkpoint.py \
        --root /path/to/levir-cd \
        --checkpoint results/experiments/full_unet_bce_aug_seed1511_tile256/best_model.pt

Protocol (same as the report): 16 non-overlapping 256x256 tiles per 1024x1024
pair, pixels scaled by 1/255, sigmoid, threshold 0.5, masks binarized at >=128,
TP/FP/FN pooled over all 64 validation pairs. Expected F1 for the locked
checkpoint: 0.7777 (summary.json best_val_f1 = 0.777720).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from levir_cd.models import build_model  # noqa: E402


def val_dir(root: Path) -> Path:
    for cand in (root / "val", root / "_extracted" / "val"):
        if (cand / "label").is_dir():
            return cand
    raise FileNotFoundError(f"No val/ folder with A, B, label under {root}")


def load(path: Path, mode: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert(mode))


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("LEVIR_DATA_ROOT"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model", default="unet")
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="optional JSON path for the result")
    args = ap.parse_args()
    if not args.root:
        raise SystemExit("Pass --root or set LEVIR_DATA_ROOT")

    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(args.model, base_channels=args.base).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()

    vdir = val_dir(Path(args.root))
    labels = sorted((vdir / "label").glob("*.png"))
    tp = fp = fn = 0
    t0 = time.time()
    for lab in labels:
        a = load(vdir / "A" / lab.name, "RGB")
        b = load(vdir / "B" / lab.name, "RGB")
        truth = load(lab, "L") >= 128
        pred = np.zeros_like(truth)
        for y in range(0, truth.shape[0], 256):
            for x in range(0, truth.shape[1], 256):
                ab = np.concatenate([a[y:y + 256, x:x + 256], b[y:y + 256, x:x + 256]], axis=2)
                t = torch.from_numpy(ab.transpose(2, 0, 1).copy()).float().div_(255.0)
                logits = model(t.unsqueeze(0).to(device))
                pred[y:y + 256, x:x + 256] = torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5
        tp += int((pred & truth).sum())
        fp += int((pred & ~truth).sum())
        fn += int((~pred & truth).sum())

    f1 = 2 * tp / (2 * tp + fp + fn)
    result = {
        "split": "val",
        "n_pairs": len(labels),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": state.get("epoch"),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": f1,
        "seconds": round(time.time() - t0, 1),
        "runtime": f"torch={torch.__version__} | device={device} | {platform.system()} {platform.machine()}",
    }
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
