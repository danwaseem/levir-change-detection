#!/usr/bin/env python3
"""E9 follow-up: memorize eight fixed real training tiles, including change masks."""
import argparse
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
sys.path.insert(0, str(ROOT / 'src'))
from levir_cd.audit import _locate_split, _files_by_stem
from levir_cd.data import ChangeTiles
from levir_cd.device import pick_device, set_seed, describe_runtime
from levir_cd.metrics import binary_counts, scores_from_counts
from levir_cd.models import build_model


def select_tiles(data_root):
    folder = _locate_split(data_root, 'train')
    if folder is None:
        raise FileNotFoundError(f'No extracted train/A, train/B, train/label under {data_root}')
    a, b, masks = [_files_by_stem(folder / part) for part in ('A', 'B', 'label')]
    if set(a) != set(b) or set(a) != set(masks):
        raise ValueError('Training pair filenames do not match')
    frame = pd.DataFrame([dict(stem=s, image_A=str(a[s]), image_B=str(b[s]), mask=str(masks[s])) for s in sorted(a)])
    ds = ChangeTiles(frame, size=256, image_size=1024, augment=False)
    positive, empty = [], []
    for row_i in np.random.default_rng(1511).permutation(len(frame)):
        row = frame.iloc[row_i]
        with Image.open(row['mask']) as im:
            if im.size != (1024, 1024):
                raise ValueError(f'Unexpected mask size: {row.stem}')
            mask = np.asarray(im.convert('L')) >= 128
        for j in range(16):
            y, x = divmod(j, 4)
            n = int(mask[y*256:(y+1)*256, x*256:(x+1)*256].sum())
            item = dict(index=int(row_i*16+j), stem=str(row.stem), x=x*256, y=y*256, changed_pixels=n)
            if 655 <= n <= 32768 and len(positive) < 6:
                positive.append(item)
            elif n == 0 and len(empty) < 2:
                empty.append(item)
            if len(positive) == 6 and len(empty) == 2:
                return ds, positive + empty
    raise RuntimeError('Could not find six positive and two empty training tiles')


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    logits = torch.cat([model(part) for part in x.split(4)])
    loss = float(F.binary_cross_entropy_with_logits(logits, y).item())
    tp, fp, fn = binary_counts(logits >= 0, y >= 0.5)
    return dict(bce=loss, **scores_from_counts(tp, fp, fn, y.numel()-tp-fp-fn))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=200)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    out = ROOT / 'results/pending/e9_overfit_mixed.json'
    if out.exists():
        raise FileExistsError(f'{out} already exists; preserve it before another run')
    set_seed(1511)
    device = pick_device()
    print(describe_runtime(device), flush=True)
    ds, selected = select_tiles(args.data_root.expanduser())
    samples = [ds[item['index']] for item in selected]
    x = torch.stack([p[0] for p in samples]).to(device)
    y = torch.stack([p[1] for p in samples]).to(device)
    for i, item in enumerate(selected):
        assert int(y[i].sum().item()) == item['changed_pixels']
        print(item, flush=True)
    model = build_model('unet', base_channels=16).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)
    initial = evaluate(model, x, y)
    print(f"Initial BCE={initial['bce']:.4f}, F1={initial['f1']:.4f}", flush=True)
    history = [dict(step=0, **initial)]
    rng = np.random.default_rng(1511)
    start = time.perf_counter()
    for step in range(1, args.steps+1):
        model.train()
        # Both mini-batches have three positive tiles and one empty tile.
        if step % 2 == 1:
            pos = rng.permutation(6)
            neg = rng.permutation(2)+6
            order = [np.r_[pos[:3], neg[0]], np.r_[pos[3:], neg[1]]]
        idx = order[(step-1)%2].tolist()
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == args.steps:
            stats = evaluate(model, x, y)
            history.append(dict(step=step, **stats))
            print(f"Step {step}: BCE={stats['bce']:.4f}, F1={stats['f1']:.4f}", flush=True)
            if stats['bce'] < 0.05 and stats['f1'] >= 0.95:
                break
    final = history[-1]
    payload = dict(id='E9_mixed', split='train only', runtime=describe_runtime(device), seed=1511,
                   model='FC-EF', base_channels=16, loss='bce', learning_rate=0.001,
                   weight_decay=0, batch_size=4, augment=False, threshold=0.5,
                   n_real_tiles=8, positive_tiles=6, empty_tiles=2, selected_tiles=selected,
                   positive_pixel_fraction=float(y.mean().item()), zero_logit_bce=float(np.log(2)),
                   initial=initial, final=final, steps=step, seconds=time.perf_counter()-start,
                   success_criteria='eval BCE < 0.05 and training F1 >= 0.95',
                   overfit_ok=final['bce'] < 0.05 and final['f1'] >= 0.95, history=history)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as f:
        json.dump(payload, f, indent=2)
        f.write('\n')
    print(f"Saved {out}; overfit_ok={payload['overfit_ok']}", flush=True)


if __name__ == '__main__':
    main()
