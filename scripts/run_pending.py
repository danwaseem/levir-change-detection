#!/usr/bin/env python3
"""Run the progress-report rows that were still pending: E9-E13.

E10, E11, and the E12 learning-rate run are full GPU trainings.
E9, E12 checks, and E13 run as soon as LEVIR-CD is on disk.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from levir_cd.audit import ensure_manifest  # noqa: E402
from levir_cd.config import ExperimentConfig  # noqa: E402
from levir_cd.data import ChangeTiles, load_split_frames  # noqa: E402
from levir_cd.device import describe_runtime, pick_device, set_seed, sync_device  # noqa: E402
from levir_cd.losses import segmentation_loss  # noqa: E402
from levir_cd.metrics import boundary_mask, scores_from_counts  # noqa: E402
from levir_cd.models import build_model  # noqa: E402
from levir_cd.train import run_experiment  # noqa: E402

PENDING = ROOT / "results" / "pending"
LOG = PENDING / "gpu_progress.log"


def log(message: str) -> None:
    PENDING.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def gpu_status() -> str:
    if not torch.cuda.is_available():
        return "CUDA not available"
    free, total = torch.cuda.mem_get_info()
    name = torch.cuda.get_device_name(0)
    used = torch.cuda.memory_allocated() / (1024**3)
    return (
        f"{name} | pytorch_allocated={used:.2f} GiB | "
        f"free={free / (1024**3):.2f} GiB | total={total / (1024**3):.2f} GiB"
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Wrote {path.relative_to(ROOT)}")


def full_cfg(**kwargs) -> ExperimentConfig:
    cfg = ExperimentConfig(
        PROJECT_ROOT=str(ROOT),
        RUN_MODE="full",
        NUM_WORKERS=4,
        **kwargs,
    )
    cfg.validate()
    return cfg


def run_full(role: str, cfg: ExperimentConfig) -> None:
    summary_path = cfg.run_dir / "summary.json"
    if summary_path.is_file() and (cfg.run_dir / "best_model.pt").is_file():
        log(f"SKIP {role} {cfg.run_name} (already finished) | {gpu_status()}")
        return
    log(f"START {role} {cfg.run_name} | {gpu_status()}")
    started = time.perf_counter()
    summary = run_experiment(cfg)
    minutes = (time.perf_counter() - started) / 60
    log(
        f"DONE {role} {cfg.run_name} | best_val_f1={summary.get('best_val_f1')} "
        f"| minutes={minutes:.1f} | {gpu_status()}"
    )


def run_e9(device: torch.device) -> dict:
    out = PENDING / "e9_overfit.json"
    if out.is_file():
        log("SKIP E9 (already written)")
        return json.loads(out.read_text(encoding="utf-8"))
    manifest = ROOT / "results" / "levir_audit" / "split_manifest.csv"
    train_df, _ = load_split_frames(manifest)
    frame = train_df.iloc[:1].reset_index(drop=True)
    tiles = ChangeTiles(frame, size=256, image_size=1024, augment=False)
    xs, ys = [], []
    for index in range(8):
        x, y = tiles[index]
        xs.append(x)
        ys.append(y)
    batch_x = torch.stack(xs).to(device)
    batch_y = torch.stack(ys).to(device)
    set_seed(1511)
    model = build_model("unet", base_channels=16).to(device)
    model.train()
    with torch.no_grad():
        initial_logits = model(batch_x)
        initial_bce = float(F.binary_cross_entropy_with_logits(initial_logits, batch_y))
        zero_bce = float(F.binary_cross_entropy_with_logits(torch.zeros_like(initial_logits), batch_y))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    losses = []
    for step in range(1, 201):
        optimizer.zero_grad(set_to_none=True)
        loss = segmentation_loss(model(batch_x), batch_y, kind="bce")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        if step == 1 or step % 20 == 0 or losses[-1] < 0.02:
            log(f"E9 overfit step {step}/200 | bce={losses[-1]:.4f} | {gpu_status()}")
        if losses[-1] < 0.02:
            break
    payload = {
        "id": "E9",
        "question": "Is the real-data pipeline sound?",
        "device": str(device),
        "gpu": gpu_status(),
        "n_real_tiles": 8,
        "positive_pixel_fraction": float(batch_y.mean()),
        "initial_bce": initial_bce,
        "zero_logit_bce": zero_bce,
        "target_initial_bce": 0.69,
        "initial_bce_near_ln2": abs(initial_bce - 0.693147) < 0.15,
        "steps": len(losses),
        "final_bce": losses[-1],
        "overfit_ok": losses[-1] < 0.05,
        "loss_curve": losses,
    }
    write_json(out, payload)
    log(
        f"E9 initial BCE={initial_bce:.4f} (zero-logit reference {zero_bce:.4f}) "
        f"| after {len(losses)} steps {losses[-1]:.4f}"
    )
    return payload


def _pair_arrays(row) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with Image.open(row.image_A) as source:
        a = np.array(source.convert("RGB"))
    with Image.open(row.image_B) as source:
        b = np.array(source.convert("RGB"))
    with Image.open(row["mask"]) as source:
        mask = np.asarray(source.convert("L")) >= 128
    return a, b, mask


def _tensor_from(a: np.ndarray, b: np.ndarray) -> torch.Tensor:
    stacked = np.concatenate([a, b], axis=2).transpose(2, 0, 1)
    return torch.from_numpy(stacked).float().div_(255.0)


@torch.no_grad()
def _predict_tiled(model, a, b, device) -> np.ndarray:
    pred = np.zeros(a.shape[:2], dtype=bool)
    for y in range(0, a.shape[0], 256):
        for x in range(0, a.shape[1], 256):
            tile = _tensor_from(a[y : y + 256, x : x + 256], b[y : y + 256, x : x + 256])
            logits = model(tile.unsqueeze(0).to(device))
            pred[y : y + 256, x : x + 256] = torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5
    return pred


@torch.no_grad()
def _predict_full(model, a, b, device) -> np.ndarray:
    logits = model(_tensor_from(a, b).unsqueeze(0).to(device))
    return torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5


def _counts(pred: np.ndarray, truth: np.ndarray) -> dict:
    pred_t = torch.from_numpy(pred)
    truth_t = torch.from_numpy(truth)
    tp = int((pred_t & truth_t).sum())
    fp = int((pred_t & ~truth_t).sum())
    fn = int((~pred_t & truth_t).sum())
    tn = int(pred_t.numel()) - tp - fp - fn
    return scores_from_counts(tp, fp, fn, tn)


def _boundary_f1(pred: np.ndarray, truth: np.ndarray, radius: int) -> float:
    pred_b = boundary_mask(torch.from_numpy(pred)[None, None].float())[0, 0]
    truth_b = boundary_mask(torch.from_numpy(truth)[None, None].float())[0, 0]
    kernel = 2 * radius + 1
    pred_band = F.max_pool2d(pred_b.float()[None, None], kernel, stride=1, padding=radius)[0, 0] > 0.5
    truth_band = F.max_pool2d(truth_b.float()[None, None], kernel, stride=1, padding=radius)[0, 0] > 0.5
    tp = int((pred_b & truth_band).sum())
    fp = int((pred_b & ~truth_band).sum())
    fn = int((truth_b & ~pred_band).sum())
    return scores_from_counts(tp, fp, fn, tn=0)["f1"]


def _load_unet(checkpoint: Path, device: torch.device, base: int = 16):
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_model("unet", base_channels=base).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()
    return model


def run_e12_eval(device: torch.device) -> dict:
    out = PENDING / "e12_eval.json"
    checkpoint = ROOT / "results" / "experiments" / "full_unet_bce_aug_seed1511_tile256" / "best_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing locked checkpoint: {checkpoint}")
    if out.is_file():
        log("SKIP E12 eval (already written)")
        return json.loads(out.read_text(encoding="utf-8"))
    log(f"START E12 eval on locked FC-EF checkpoint | {gpu_status()}")
    model = _load_unet(checkpoint, device, base=16)
    manifest = ROOT / "results" / "levir_audit" / "split_manifest.csv"
    _, val_df = load_split_frames(manifest)
    tiled_tp = tiled_fp = tiled_fn = 0
    full_tp = full_fp = full_fn = 0
    b1_tp = b1_fp = b1_fn = 0
    b3_tp = b3_fp = b3_fn = 0
    jitter_scores = {0.8: [0, 0, 0], 1.2: [0, 0, 0]}
    for _, row in val_df.iterrows():
        a, b, mask = _pair_arrays(row)
        tiled = _predict_tiled(model, a, b, device)
        full = _predict_full(model, a, b, device)
        for pred, bucket in ((tiled, "tiled"), (full, "full")):
            tp = int(np.logical_and(pred, mask).sum())
            fp = int(np.logical_and(pred, ~mask).sum())
            fn = int(np.logical_and(~pred, mask).sum())
            if bucket == "tiled":
                tiled_tp += tp
                tiled_fp += fp
                tiled_fn += fn
            else:
                full_tp += tp
                full_fp += fp
                full_fn += fn
        for radius, slot in ((1, "b1"), (3, "b3")):
            pred_b = boundary_mask(torch.from_numpy(tiled)[None, None].float())[0, 0]
            truth_b = boundary_mask(torch.from_numpy(mask)[None, None].float())[0, 0]
            kernel = 2 * radius + 1
            pred_band = F.max_pool2d(pred_b.float()[None, None], kernel, stride=1, padding=radius)[0, 0] > 0.5
            truth_band = F.max_pool2d(truth_b.float()[None, None], kernel, stride=1, padding=radius)[0, 0] > 0.5
            tp = int((pred_b & truth_band).sum())
            fp = int((pred_b & ~truth_band).sum())
            fn = int((truth_b & ~pred_band).sum())
            if slot == "b1":
                b1_tp += tp
                b1_fp += fp
                b1_fn += fn
            else:
                b3_tp += tp
                b3_fp += fp
                b3_fn += fn
        for factor in (0.8, 1.2):
            bright = np.clip(b.astype(np.float32) * factor, 0, 255).astype(np.uint8)
            pred = _predict_tiled(model, a, bright, device)
            jitter_scores[factor][0] += int(np.logical_and(pred, mask).sum())
            jitter_scores[factor][1] += int(np.logical_and(pred, ~mask).sum())
            jitter_scores[factor][2] += int(np.logical_and(~pred, mask).sum())
    def f1_of(tp, fp, fn):
        return scores_from_counts(tp, fp, fn, tn=0)["f1"]
    payload = {
        "id": "E12-eval",
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "split": "val",
        "n_pairs": int(len(val_df)),
        "tiled_f1": f1_of(tiled_tp, tiled_fp, tiled_fn),
        "stitched_full_image_f1": f1_of(full_tp, full_fp, full_fn),
        "boundary_f1_1px": f1_of(b1_tp, b1_fp, b1_fn),
        "boundary_f1_3px": f1_of(b3_tp, b3_fp, b3_fn),
        "brightness_jitter_f1": {
            "b_x0.8": f1_of(*jitter_scores[0.8]),
            "b_x1.2": f1_of(*jitter_scores[1.2]),
        },
        "gpu": gpu_status(),
    }
    write_json(out, payload)
    log(
        f"E12 tiled F1={payload['tiled_f1']:.4f} | full-image F1={payload['stitched_full_image_f1']:.4f} "
        f"| boundary 1px={payload['boundary_f1_1px']:.4f} | 3px={payload['boundary_f1_3px']:.4f}"
    )
    return payload


def run_e13() -> dict:
    out = PENDING / "e13_geolocation.json"
    if out.is_file():
        log("SKIP E13 (already written)")
        return json.loads(out.read_text(encoding="utf-8"))
    manifest = pd.read_csv(ROOT / "results" / "levir_audit" / "split_manifest.csv")
    gps = 0
    checked = 0
    for path in manifest["image_A"].head(30):
        checked += 1
        with Image.open(path) as image:
            exif = image.getexif()
            if exif and any("GPS" in str(tag) for tag in exif.keys()):
                gps += 1
            info = dict(image.info)
            if any(key.lower() in {"gps", "latitude", "longitude"} for key in info):
                gps += 1
    payload = {
        "id": "E13",
        "question": "Any residual geographic leakage?",
        "images_checked_for_coordinates": checked,
        "images_with_lat_long": gps,
        "status": "blocked" if gps == 0 else "computed",
        "note": (
            "The public LEVIR-CD train/val/test archives do not store per-image latitude "
            "or longitude. Filename-stem overlap is already 0. A neighbourhood distance "
            "audit needs coordinates that are not in this release, so it was not invented."
        ),
    }
    write_json(out, payload)
    log(f"E13 lat/long fields found in {gps}/{checked} sampled images")
    return payload


def training_queue() -> list[tuple[str, ExperimentConfig]]:
    queue: list[tuple[str, ExperimentConfig]] = []
    for seed in (42, 123):
        queue.append(("E10", full_cfg(MODEL="siamese_conc", LOSS="bce_dice", AUGMENT=True, SEED=seed)))
        queue.append(("E10", full_cfg(MODEL="unet", LOSS="bce", AUGMENT=True, SEED=seed)))
        queue.append(("E10", full_cfg(MODEL="unet", LOSS="bce_dice", AUGMENT=False, SEED=seed)))
    queue.append((
        "E12",
        full_cfg(
            MODEL="unet",
            LOSS="bce",
            AUGMENT=True,
            SEED=1511,
            LEARNING_RATE=5e-4,
            BATCH_SIZE=8,
            USE_COSINE=True,
        ),
    ))
    for model in ("unet", "siamese_diff", "siamese_conc"):
        queue.append((
            "E11",
            full_cfg(MODEL=model, LOSS="bce_dice", AUGMENT=True, SEED=1511, BASE_CHANNELS=32),
        ))
    return queue


def main() -> int:
    log(f"Pending run starting | {describe_runtime(pick_device())}")
    log(gpu_status())
    torch.backends.cudnn.benchmark = True
    manifest = ROOT / "results" / "levir_audit" / "split_manifest.csv"
    if manifest.is_file():
        sample = pd.read_csv(manifest, nrows=1)
        sample_path = Path(str(sample.iloc[0]["image_A"]))
        if not sample_path.is_file():
            log(f"Manifest points at another machine ({sample_path}). Rebuilding after download.")
            manifest.unlink()
    log("Ensuring LEVIR-CD manifest (download if needed)")
    ensure_manifest(ROOT)
    device = pick_device()
    if device.type != "cuda":
        log("STOP: these pending runs were requested on GPU and CUDA is not active")
        return 1
    run_e9(device)
    run_e13()
    run_e12_eval(device)
    for role, cfg in training_queue():
        run_full(role, cfg)
    log(f"ALL PENDING ROWS FINISHED | {gpu_status()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
