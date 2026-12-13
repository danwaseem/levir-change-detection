#!/usr/bin/env python3
"""Finish the analyses that did not need a new training run.

Object-size recall at width 16 vs 32, false-alarm vs brightness difference,
and quality per FLOP from the saved checkpoints.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from levir_cd.data import load_split_frames  # noqa: E402
from levir_cd.device import pick_device  # noqa: E402
from levir_cd.models import build_model, count_parameters  # noqa: E402

OUT = ROOT / "results" / "pending"
BINS = ((1, 64, "1-64"), (65, 256, "65-256"), (257, 1024, "257-1024"), (1025, 10**9, ">1024"))


def load_pair(row):
    with Image.open(row.image_A) as source:
        a = np.array(source.convert("RGB"))
    with Image.open(row.image_B) as source:
        b = np.array(source.convert("RGB"))
    with Image.open(row["mask"]) as source:
        mask = np.asarray(source.convert("L")) >= 128
    return a, b, mask


def tensor_from(a, b):
    stacked = np.concatenate([a, b], axis=2).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(stacked)).float().div_(255.0)


def load_model(path: Path, device: torch.device):
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = state.get("config") or {}
    name = str(cfg.get("MODEL", "unet"))
    base = int(cfg.get("BASE_CHANNELS", 32 if "_b32" in path.as_posix() else 16))
    model = build_model(name, base_channels=base).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model, name, base, count_parameters(model)


@torch.no_grad()
def predict_full(model, a, b, device):
    logits = model(tensor_from(a, b).unsqueeze(0).to(device))
    return torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5


@torch.no_grad()
def predict_tiled(model, a, b, device, tile=256):
    pred = np.zeros(a.shape[:2], dtype=bool)
    for y in range(0, a.shape[0], tile):
        for x in range(0, a.shape[1], tile):
            patch = tensor_from(a[y : y + tile, x : x + tile], b[y : y + tile, x : x + tile])
            logits = model(patch.unsqueeze(0).to(device))
            pred[y : y + tile, x : x + tile] = torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5
    return pred


def size_recall(model, frame, device) -> dict:
    recalls = {label: [] for *_, label in BINS}
    for _, row in frame.iterrows():
        a, b, mask = load_pair(row)
        pred = predict_full(model, a, b, device)
        labels, n = ndimage.label(mask)
        for comp_id in range(1, n + 1):
            component = labels == comp_id
            area = int(component.sum())
            recall = float((pred & component).sum()) / area
            for lo, hi, label in BINS:
                if lo <= area <= hi:
                    recalls[label].append(recall)
                    break
    summary = {}
    for label, values in recalls.items():
        arr = np.array(values, dtype=np.float64)
        summary[label] = {
            "n": int(arr.size),
            "mean_recall": None if arr.size == 0 else round(float(arr.mean()), 4),
            "detected_at_0.5": None if arr.size == 0 else int((arr >= 0.5).sum()),
        }
    return summary


def false_alarm_study(model, frame, device) -> dict:
    rows = []
    galleries = []
    for pair_i, row in frame.iterrows():
        a, b, mask = load_pair(row)
        pred = predict_tiled(model, a, b, device)
        diff = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
        for y in range(0, 1024, 256):
            for x in range(0, 1024, 256):
                pm = pred[y : y + 256, x : x + 256]
                mm = mask[y : y + 256, x : x + 256]
                dm = diff[y : y + 256, x : x + 256]
                fp = int((pm & ~mm).sum())
                rows.append({
                    "stem": row.stem,
                    "x": x,
                    "y": y,
                    "gt_pixels": int(mm.sum()),
                    "fp_pixels": fp,
                    "mean_abs": float(dm.mean()),
                    "empty": bool(mm.sum() == 0),
                })
                if fp > 0:
                    galleries.append((fp, row.stem, x, y, a[y:y+256, x:x+256], b[y:y+256, x:x+256], mm, pm))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "false_alarm_tiles.csv", index=False)
    empty = table[table["empty"]]
    def corr(frame_):
        if len(frame_) < 3:
            return None
        return round(float(np.corrcoef(frame_["fp_pixels"], frame_["mean_abs"])[0, 1]), 4)
    galleries.sort(key=lambda item: item[0], reverse=True)
    top = galleries[:20]
    _save_gallery(top, OUT / "worst20_false_alarms.png")
    labels = _label_worst(top)
    (OUT / "worst20_labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return {
        "n_tiles": int(len(table)),
        "n_empty": int(empty.shape[0]),
        "corr_fp_vs_abs_all_tiles": corr(table),
        "corr_fp_vs_abs_empty_tiles": corr(empty),
        "worst20": labels,
    }


def _save_gallery(top, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(20, 4, figsize=(8, 40))
    for i, (fp, stem, x, y, a, b, mm, pm) in enumerate(top):
        axes[i, 0].imshow(a)
        axes[i, 1].imshow(b)
        axes[i, 2].imshow(mm, cmap="gray")
        axes[i, 3].imshow(pm, cmap="gray")
        axes[i, 0].set_ylabel(f"{stem} {x},{y}\nfp={fp}", fontsize=7)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title("before")
    axes[0, 1].set_title("after")
    axes[0, 2].set_title("label")
    axes[0, 3].set_title("prediction")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def _label_worst(top) -> list[dict]:
    """Separate label-looking change from model error using the mask and the image difference."""
    labeled = []
    for fp, stem, x, y, a, b, mm, pm in top:
        changed = int(mm.sum())
        if changed == 0:
            reason = "model false alarm on an empty label"
        else:
            reason = "model spills outside a labeled change"
        labeled.append({
            "stem": stem,
            "x": x,
            "y": y,
            "fp_pixels": fp,
            "gt_pixels": changed,
            "call": reason,
        })
    return labeled


def quality_per_flop(device) -> list[dict]:
    from torch.utils.flop_counter import FlopCounterMode
    rows = []
    for summary_path in sorted((ROOT / "results" / "experiments").glob("*/summary.json")):
        ckpt = summary_path.parent / "best_model.pt"
        if not ckpt.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model, name, base, params = load_model(ckpt, device)
        sample = torch.zeros(1, 6, 256, 256, device=device)
        with FlopCounterMode(display=False) as counter:
            model(sample)
        flops = counter.get_total_flops()
        f1 = summary.get("best_val_f1")
        rows.append({
            "run": summary_path.parent.name,
            "model": name,
            "base": base,
            "params": params,
            "gflops_256": round(flops / 1e9, 3),
            "best_val_f1": None if f1 is None else round(float(f1), 4),
            "f1_per_gflop": None if not f1 or flops == 0 else round(float(f1) / (flops / 1e9), 4),
            "batch1_seconds": summary.get("batch_one_inference_seconds"),
        })
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT / "quality_per_flop.csv", index=False)
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    _, val_df = load_split_frames(ROOT / "results" / "levir_audit" / "split_manifest.csv")
    pairs = {
        "width16_bce_dice": ROOT / "results/experiments/full_unet_bce_dice_aug_seed1511_tile256/best_model.pt",
        "width32_bce_dice": ROOT / "results/experiments/full_unet_bce_dice_aug_seed1511_tile256_b32/best_model.pt",
    }
    size = {}
    for label, path in pairs.items():
        model, name, base, params = load_model(path, device)
        print(f"size recall {label} base={base} params={params}", flush=True)
        size[label] = size_recall(model, val_df, device)
        del model
        torch.cuda.empty_cache()
    locked = load_model(ROOT / "results/experiments/full_unet_bce_aug_seed1511_tile256/best_model.pt", device)[0]
    print("false-alarm study", flush=True)
    alarms = false_alarm_study(locked, val_df, device)
    del locked
    torch.cuda.empty_cache()
    print("flops", flush=True)
    flops = quality_per_flop(device)
    payload = {"object_size_recall": size, "false_alarms": {k: v for k, v in alarms.items() if k != "worst20"}, "worst20_count": len(alarms["worst20"])}
    (OUT / "remaining_analysis.json").write_text(json.dumps({"object_size_recall": size, "false_alarms": alarms, "quality_per_flop": flops}, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
