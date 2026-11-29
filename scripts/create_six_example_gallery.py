#!/usr/bin/env python3
"""Render six documented locked-test tiles from the frozen FC-EF checkpoint.

Does not train, select thresholds, or modify test-result CSVs. Compares
reproduced TP/FP/FN with the saved CUDA tile metrics and reports differences.
Aborts if any count differs by more than a small, documented tolerance.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from levir_cd.models import build_model

EXAMPLES = [
    (72, 'Success: large building change'),
    (939, 'Success: smaller change'),
    (95, 'False alarm: empty ground truth'),
    (33, 'Miss: true change overlooked'),
    (762, 'Localization: no pixel overlap'),
    (720, 'Over-segmentation: too many pixels'),
]


def args_parse():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=('cpu', 'mps'), default='cpu',
                   help='Inference device; CPU avoids MPS-specific numerical differences')
    p.add_argument('--max-count-delta', type=int, default=64,
                   help='Maximum permitted absolute delta for each of TP, FP, FN. '
                        'Abort if any count exceeds this limit (default: 64 pixels).')
    p.add_argument('--data-root', required=True, type=Path,
                   help='Directory containing test/A, test/B, test/label')
    p.add_argument('--checkpoint', type=Path,
                   default=ROOT / 'results/experiments/full_unet_bce_aug_seed1511_tile256/best_model.pt')
    p.add_argument('--metrics', type=Path,
                   default=ROOT / 'results/locked_test/full_unet_bce_aug_seed1511_tile256/per_image_test_metrics.csv')
    p.add_argument('--output-dir', type=Path,
                   default=ROOT / 'results/locked_test/full_unet_bce_aug_seed1511_tile256')
    return p.parse_args()


def read_test_pairs(root):
    folder = root / 'test'
    by_kind = {}
    for kind in ('A', 'B', 'label'):
        sub = folder / kind
        if not sub.is_dir():
            raise FileNotFoundError(f'Missing directory: {sub}')
        by_kind[kind] = {p.stem: p for p in sub.iterdir()
                         if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}}
    stems = sorted(set(by_kind['A']))
    if not (set(stems) == set(by_kind['B']) == set(by_kind['label'])):
        raise ValueError('A/B/label filename stems differ; cannot trust index mapping.')
    if len(stems) != 128:
        raise ValueError(f'Expected 128 test pairs, got {len(stems)}.')
    return stems, by_kind


def get_tile(stems, by_kind, index, tile_size=256, image_size=1024):
    tiles_per_side = image_size // tile_size
    pair_index, within = divmod(index, tiles_per_side ** 2)
    y = (within // tiles_per_side) * tile_size
    x = (within % tiles_per_side) * tile_size
    rect = (x, y, x + tile_size, y + tile_size)
    stem = stems[pair_index]
    images = {}
    for kind in ('A', 'B', 'label'):
        with Image.open(by_kind[kind][stem]) as im:
            if im.size != (image_size, image_size):
                raise ValueError(f'Unexpected image size at {by_kind[kind][stem]}: {im.size}')
            images[kind] = np.asarray(im.convert('L' if kind == 'label' else 'RGB').crop(rect))
    return stem, images['A'], images['B'], images['label'] >= 128


def load_metrics(path):
    with path.open(newline='', encoding='utf-8') as f:
        return {int(row['sample_index']): row for row in csv.DictReader(f)}


def predictions(model, samples, device):
    output = []
    with torch.inference_mode():
        for index, title, stem, a, b, gt in samples:
            x = np.concatenate([a, b], axis=2).transpose(2, 0, 1).copy()
            x = torch.from_numpy(x).unsqueeze(0).float().div_(255.0).to(device)
            prob = torch.sigmoid(model(x))[0, 0].detach().cpu().numpy()
            pred = prob >= 0.5
            tp = int(np.logical_and(gt, pred).sum())
            fp = int(np.logical_and(~gt, pred).sum())
            fn = int(np.logical_and(gt, ~pred).sum())
            output.append((index, title, stem, a, b, gt, pred, tp, fp, fn))
    return output


def render(rows, output_path, heading):
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(13.2, n * 2.75 + 0.7),
                             gridspec_kw={'hspace': 0.55, 'wspace': 0.07}, squeeze=False)
    fig.suptitle(heading, fontsize=16, fontweight='bold', y=0.995)
    for i, (index, title, stem, a, b, gt, pred, tp, fp, fn) in enumerate(rows):
        for j, (im, name) in enumerate(((a, 'Before (A)'), (b, 'After (B)'),
                                       (gt, 'Ground truth'), (pred, 'Prediction @ 0.5'))):
            ax = axes[i][j]
            ax.imshow(im, cmap='gray' if j >= 2 else None, vmin=0 if j >= 2 else None,
                      vmax=1 if j >= 2 else None, interpolation='nearest')
            ax.set_title(name, fontsize=10, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        left_ax = axes[i][0]
        left_ax.text(0, -0.11,
                     f'Tile {index} | {title} | GT {int(gt.sum()):,} px, pred {int(pred.sum()):,} px | '
                     f'P {precision:.3f}, R {recall:.3f}, F1 {f1:.3f}',
                     transform=left_ax.transAxes, fontsize=9, va='top', clip_on=False)
    fig.subplots_adjust(top=0.955, bottom=0.035, left=0.02, right=0.99)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Wrote {output_path}')


def main():
    args = args_parse()
    stems, paths = read_test_pairs(args.data_root.expanduser().resolve())
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    rows = load_metrics(args.metrics)
    device = torch.device(args.device)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS was requested but is not available.')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = checkpoint.get('config') or {}
    if str(cfg.get('MODEL')) != 'unet' or int(cfg.get('BASE_CHANNELS', -1)) != 16:
        raise ValueError(f'Unexpected checkpoint architecture: {cfg}')
    if float(cfg.get('THRESHOLD', -1)) != 0.5 or int(cfg.get('TILE_SIZE', -1)) != 256:
        raise ValueError(f'Unexpected checkpoint threshold or tile size: {cfg}')
    model = build_model('unet', base_channels=16).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    samples = [(idx, title, *get_tile(stems, paths, idx)) for idx, title in EXAMPLES]
    output = predictions(model, samples, device)

    print(f'Inference device: {device}; comparing each tile with saved CUDA metrics...')
    differences = []
    excess = []
    for index, title, stem, a, b, gt, pred, tp, fp, fn in output:
        if index not in rows:
            raise ValueError(f'Tile {index} missing in metrics CSV')
        saved = rows[index]
        actual = (tp, fp, fn)
        expected = tuple(int(saved[key]) for key in ('tp', 'fp', 'fn'))
        deltas = tuple(x - y for x, y in zip(actual, expected))
        if any(deltas):
            differences.append((index, deltas))
            print(f'  DIFFERENCE tile {index} ({stem}): Mac TP/FP/FN={actual}; '
                  f'original CUDA={expected}; delta={deltas}')
        else:
            print(f'  EXACT tile {index} ({stem}): TP={tp}, FP={fp}, FN={fn}')
        if any(abs(d) > args.max_count_delta for d in deltas):
            excess.append((index, deltas))
    if excess:
        raise RuntimeError(
            f'Aborting: unexpectedly large count differences {excess}. '
            'No figures written. Investigate tile mapping/checkpoint before proceeding.'
        )
    if differences:
        print('NOTE: Figures show reproduced Mac predictions at the original frozen '
              'threshold. Their captions use reproduced counts, NOT the saved CUDA counts.')
        print('Original locked-test CSV and metrics remain untouched.')
    else:
        print('All six samples reproduce the saved CUDA counts exactly.')

    out = args.output_dir
    render(output, out / 'six_annotated_examples.png',
           'LEVIR-CD locked test: six annotated cases (FC-EF U-Net, BCE, threshold 0.5)')
    render(output[:3], out / 'six_annotated_examples_part1.png',
           'LEVIR-CD: success cases and false alarm (tiles 72, 939, 95)')
    render(output[3:], out / 'six_annotated_examples_part2.png',
           'LEVIR-CD: miss, localization, over-segmentation (tiles 33, 762, 720)')
    print('Done. Frozen checkpoint and threshold used; saved test results were not modified.')


if __name__ == '__main__':
    main()
