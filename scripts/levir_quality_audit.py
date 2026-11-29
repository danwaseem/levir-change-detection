#!/usr/bin/env python3
"""Read-only LEVIR-CD integrity/class distribution audit. No training or inference."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, UnidentifiedImageError

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
EXPECTED = {'train': 445, 'val': 64, 'test': 128}


def directory(data_root: Path, split: str) -> Path:
    candidates = [data_root / '_extracted' / split, data_root / split]
    for p in candidates:
        if all((p / k).is_dir() for k in ('A', 'B', 'label')):
            return p
    raise FileNotFoundError(f'No A/B/label folder for {split} in {data_root}')


def inventory(folder: Path) -> tuple[dict[str, Path], list[str]]:
    files = defaultdict(list)
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            files[p.stem].append(p)
    dup = sorted(stem for stem, paths in files.items() if len(paths) != 1)
    return {stem: paths[0] for stem, paths in files.items()}, dup


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument('--data-root', required=True, type=Path)
    a.add_argument('--output', required=True, type=Path)
    args = a.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    summaries = []
    problems = []
    hashes = defaultdict(list)
    stems_by_split = {}
    for split in ('train', 'val', 'test'):
        base = directory(args.data_root, split)
        groups = {}
        for kind in ('A', 'B', 'label'):
            groups[kind], duplicates = inventory(base / kind)
            for stem in duplicates:
                problems.append({'split': split, 'stem': stem, 'issue': f'duplicate_stem_{kind}', 'details': 'Multiple files share the same stem'})
        stems = set().union(*(set(v) for v in groups.values()))
        stems_by_split[split] = stems
        changed = total = 0
        good = 0
        odd_masks = 0
        for stem in sorted(stems):
            if not all(stem in g for g in groups.values()):
                missing = ','.join(k for k in groups if stem not in groups[k])
                problems.append({'split': split, 'stem': stem, 'issue': 'missing_triplet_files', 'details': missing})
                continue
            paths = {k: groups[k][stem] for k in groups}
            try:
                sizes = {}
                for kind, p in paths.items():
                    with Image.open(p) as im:
                        im.load()
                        sizes[kind] = im.size
                        if kind == 'label':
                            mask = np.asarray(im.convert('L'))
                if len(set(sizes.values())) != 1 or sizes['A'] != (1024, 1024):
                    problems.append({'split': split, 'stem': stem, 'issue': 'dimensions_mismatch', 'details': str(sizes)})
                    continue
                unique = np.unique(mask)
                nonbinary_count = int(np.count_nonzero((mask != 0) & (mask != 255)))
                changed_px = int(np.count_nonzero(mask >= 128))
                total_px = int(mask.size)
                changed += changed_px
                total += total_px
                good += 1
                odd_masks += nonbinary_count > 0
                rows.append({'split': split, 'stem': stem, 'changed_pixels': changed_px, 'unchanged_pixels': total_px - changed_px, 'total_pixels': total_px, 'changed_pct': round(changed_px / total_px * 100, 8), 'nonbinary_gray_pixels': nonbinary_count, 'mask_unique_values': ','.join(map(str, unique.tolist()[:20])), 'mask_unique_values_truncated': len(unique) > 20})
                if nonbinary_count:
                    problems.append({'split': split, 'stem': stem, 'issue': 'nonbinary_grayscale_mask', 'details': f'{nonbinary_count} pixels; values: {unique[:20].tolist()}'})
                # Hash each source image; identical bytes can indicate duplication, not geographic proximity.
                for kind in ('A', 'B', 'label'):
                    hashes[sha256(paths[kind])].append((split, stem, kind))
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                problems.append({'split': split, 'stem': stem, 'issue': 'unreadable_file', 'details': str(exc)[:300]})
        summaries.append({'split': split, 'expected_pairs': EXPECTED[split], 'valid_pairs': good, 'changed_pixels': changed, 'unchanged_pixels': total-changed, 'total_pixels': total, 'changed_pct': round(100 * changed / total, 8) if total else None, 'unchanged_pct': round(100 * (total-changed) / total, 8) if total else None, 'masks_with_nonbinary_values': odd_masks})
    for i, s1 in enumerate(('train', 'val', 'test')):
        for s2 in ('train', 'val', 'test')[i+1:]:
            shared = stems_by_split[s1] & stems_by_split[s2]
            if shared:
                problems.append({'split': s1 + ' vs ' + s2, 'stem': '', 'issue': 'shared_stems_across_splits', 'details': f'{len(shared)} shared stems, examples: {sorted(shared)[:10]}'})
    for digest, entries in hashes.items():
        if len(entries) > 1:
            distinct_splits = {e[0] for e in entries}
            if len(distinct_splits) > 1:
                problems.append({'split': ','.join(sorted(distinct_splits)), 'stem': '', 'issue': 'identical_file_bytes_across_splits', 'details': str(entries[:10])})
    for filename, fields, records in [
        ('class_distribution.csv', ['split','expected_pairs','valid_pairs','changed_pixels','unchanged_pixels','total_pixels','changed_pct','unchanged_pct','masks_with_nonbinary_values'], summaries),
        ('image_mask_quality.csv', ['split','stem','changed_pixels','unchanged_pixels','total_pixels','changed_pct','nonbinary_gray_pixels','mask_unique_values','mask_unique_values_truncated'], rows),
        ('quality_issues.csv', ['split','stem','issue','details'], problems),
    ]:
        with (args.output / filename).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    print('Summary:')
    for row in summaries:
        print(f"  {row['split']}: {row['valid_pairs']}/{row['expected_pairs']} valid pairs; changed={row['changed_pct']}%; nonbinary masks={row['masks_with_nonbinary_values']}")
    print(f'Quality findings: {len(problems)} (review quality_issues.csv; findings are not automatically mislabeled images)')
    print('Saved in:', args.output.resolve())
    print('Important: File hashes and filename overlap cannot establish geographic independence.')

if __name__ == '__main__':
    main()
