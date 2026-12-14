"""Hash every LEVIR-CD label mask and report byte-identical groups and nonbinary pixels.

Read-only: it opens the label PNGs, never writes to the dataset, and touches no
model or result file other than its own JSON output.

    python scripts/label_hash_audit.py --root /path/to/levir-cd
    # or set LEVIR_DATA_ROOT; writes results/levir_audit/label_hash_audit.json

The root may hold <split>/label/ directly or under _extracted/<split>/label/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "levir_audit" / "label_hash_audit.json"
SPLITS = ("train", "val", "test")


def label_dir(root: Path, split: str) -> Path:
    for cand in (root / split / "label", root / "_extracted" / split / "label"):
        if cand.is_dir():
            return cand
    raise FileNotFoundError(f"No label folder for split '{split}' under {root}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("LEVIR_DATA_ROOT"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if not args.root:
        raise SystemExit("Pass --root or set LEVIR_DATA_ROOT")
    root = Path(args.root)

    groups: dict[str, list[str]] = defaultdict(list)
    n_masks = {}
    total_px = changed_px = nonbinary_px = 0
    nonbinary_masks: dict[str, int] = defaultdict(int)
    empty_by_split: dict[str, int] = defaultdict(int)
    for split in SPLITS:
        files = sorted(label_dir(root, split).glob("*.png"))
        n_masks[split] = len(files)
        for f in files:
            raw = f.read_bytes()
            groups[hashlib.sha256(raw).hexdigest()].append(f"{split}/{f.name}")
            arr = np.array(Image.open(f).convert("L"))
            total_px += arr.size
            changed_px += int((arr >= 128).sum())
            nb = int(((arr != 0) & (arr != 255)).sum())
            if nb:
                nonbinary_px += nb
                nonbinary_masks[split] += 1
            if not (arr >= 128).any():
                empty_by_split[split] += 1

    # Before/after images: byte hashes only (no decoding), to check exact duplication.
    img_groups: dict[str, list[str]] = defaultdict(list)
    for split in SPLITS:
        base = label_dir(root, split).parent
        for part in ("A", "B"):
            for f in sorted((base / part).glob("*.png")):
                img_groups[hashlib.sha256(f.read_bytes()).hexdigest()].append(f"{split}/{part}/{f.name}")
    image_dups = [sorted(m) for m in img_groups.values() if len(m) > 1]

    dup_groups = []
    for digest, members in groups.items():
        if len(members) > 1:
            per_split = {s: sum(m.startswith(s + "/") for m in members) for s in SPLITS}
            dup_groups.append({"sha256": digest, "count": len(members), "per_split": per_split, "members": sorted(members)})
    dup_groups.sort(key=lambda g: -g["count"])

    result = {
        "description": "SHA-256 of every label PNG; byte-identical groups; nonbinary pixel counts",
        "n_masks": n_masks,
        "empty_masks_per_split": {s: empty_by_split.get(s, 0) for s in SPLITS},
        "duplicate_label_groups": dup_groups,
        "n_images_hashed": sum(len(m) for m in img_groups.values()),
        "byte_identical_image_groups": image_dups,
        "total_mask_pixels": total_px,
        "changed_pixels_at_ge128": changed_px,
        "nonbinary_pixels": nonbinary_px,
        "nonbinary_fraction_of_all_pixels": nonbinary_px / total_px,
        "nonbinary_fraction_of_changed_pixels": nonbinary_px / changed_px if changed_px else None,
        "masks_with_nonbinary_values": {s: nonbinary_masks.get(s, 0) for s in SPLITS},
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"masks {n_masks} | empty {result['empty_masks_per_split']}")
    for g in dup_groups:
        print(f"identical group of {g['count']}: {g['per_split']}")
    print(f"images hashed {result['n_images_hashed']} | byte-identical image groups {len(image_dups)}")
    print(f"nonbinary {nonbinary_px} px = {result['nonbinary_fraction_of_all_pixels']:.3e} of {total_px:,} "
          f"({result['nonbinary_fraction_of_changed_pixels']:.3e} of {changed_px:,} changed)")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
