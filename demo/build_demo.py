#!/usr/bin/env python3
"""Build the in-browser change-detection demo page.

    python demo/build_demo.py path/to/best_model.pt

Runs the locked FC-EF checkpoint over the example tiles in demo/examples/,
stores each tile's probability map as an 8-bit PNG, and embeds images, maps and
ground truth into a single self-contained HTML file at demo/site/index.html.

Thresholding happens in the browser against the stored probabilities, so the
slider is live while every probability still comes from this model. Inference
cannot run in the page itself: the artifact sandbox blocks the runtime fetches
onnxruntime-web needs for its WASM binary.

Without a checkpoint argument the script exports random weights so the page
pipeline can be exercised; such a page must never be published.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from levir_cd.models import build_model, count_parameters  # noqa: E402

TILE = 256
EX_DIR = Path(__file__).resolve().parent / "examples"
OUT = Path(__file__).resolve().parent / "site" / "index.html"


def data_uri(path: Path) -> str:
    mime = "image/png" if path.suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def png_uri(array_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(array_u8, mode="L").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def scores(prob: np.ndarray, truth: np.ndarray, threshold: float = 0.5) -> dict:
    pred = prob >= threshold
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {
        "f1": f1,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "changed_px": int(truth.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", help="best_model.pt (omit for a random-weight dry run)")
    ap.add_argument("--base", type=int, default=16)
    args = ap.parse_args()

    model = build_model("unet", base_channels=args.base).eval()
    epoch = seed = loss = None
    if args.checkpoint:
        blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = blob.get("model_state", blob) if isinstance(blob, dict) else blob
        model.load_state_dict(state)
        cfg = (blob.get("config") or {}) if isinstance(blob, dict) else {}
        epoch, seed, loss = blob.get("epoch"), cfg.get("SEED"), cfg.get("LOSS")
        print(f"loaded {args.checkpoint} — epoch {epoch}, seed {seed}, loss {loss}")
    else:
        print("!! NO CHECKPOINT — random weights, dry run only, DO NOT PUBLISH")

    examples = []
    for i in range(1, 5):
        pa, pb, pg = EX_DIR / f"ex{i}_a.jpg", EX_DIR / f"ex{i}_b.jpg", EX_DIR / f"ex{i}_gt.png"
        a = np.asarray(Image.open(pa).convert("RGB"), dtype=np.uint8)
        b = np.asarray(Image.open(pb).convert("RGB"), dtype=np.uint8)
        gt = np.asarray(Image.open(pg).convert("L")) >= 128

        # Same preprocessing as ChangeTiles: concat(A,B) -> CHW -> /255.
        x = np.concatenate([a, b], axis=2).transpose(2, 0, 1)[None]
        tensor = torch.from_numpy(np.ascontiguousarray(x)).float().div_(255.0)
        with torch.no_grad():
            prob = torch.sigmoid(model(tensor))[0, 0].numpy()

        s = scores(prob, gt)
        print(f"  tile {i}: F1@0.50 {s['f1']:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}  "
              f"labelled {s['changed_px']} px")
        examples.append({
            "a": data_uri(pa),
            "b": data_uri(pb),
            "gt": data_uri(pg),
            "prob": png_uri(np.round(prob * 255).clip(0, 255).astype(np.uint8)),
            "label": f"F1 {s['f1']:.2f} · {s['changed_px']} px",
        })

    payload = {
        "examples": examples,
        "spec": [
            "FC-EF, base=16",
            f"{count_parameters(model):,} params",
            f"seed {seed}" if seed is not None else "seed —",
            f"{loss.upper()} loss" if loss else "BCE loss",
            f"best epoch {epoch}" if epoch is not None else "best epoch —",
            "256×256 tiles",
            "0.5 m / pixel",
        ],
    }

    template = (Path(__file__).resolve().parent / "template.html").read_text()
    page = template.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page)
    print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")
    if not args.checkpoint:
        print("dry run: page contains random-weight predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
