"""Build the compact success/failure panel used on deck slide 10. Read-only on results.

It crops tiles out of the two saved six-example gallery figures (made from the
frozen checkpoint by scripts/create_six_example_gallery.py) and reads per-tile
F1 from the locked-test per-tile CSV. Nothing is re-scored.

    python scripts/make_deck_gallery.py
    # writes report/figures_compressed/deck_success_failure_panel.jpg
"""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures_compressed"
PER_TILE = ROOT / "results" / "locked_test" / "full_unet_bce_aug_seed1511_tile256" / "per_image_test_metrics.csv"
OUT = FIG / "deck_success_failure_panel.jpg"

# Axis frames in the 1600x1222 gallery figures (3 rows x 4 columns, 1-px frames).
ROW_Y = [(61, 329), (477, 745), (893, 1161)]
COL_X = {"after": (448, 716), "truth": (883, 1152), "pred": (1318, 1587)}
# (figure, row, tile, verdict, short description)
ROWS = [
    ("six_annotated_part1.jpg", 0, 72, "Success", "large change"),
    ("six_annotated_part1.jpg", 1, 939, "Success", "small change"),
    ("six_annotated_part2.jpg", 0, 33, "Failure", "missed change"),
    ("six_annotated_part2.jpg", 2, 720, "Failure", "over-segmented"),
]
GREEN, RED, INK = (14, 124, 134), (194, 85, 61), (17, 24, 29)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for base in ("/usr/share/fonts/truetype/dejavu", "/Library/Fonts", "/System/Library/Fonts/Supplemental"):
        p = Path(base) / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def main() -> int:
    with PER_TILE.open(newline="") as fh:
        f1 = {int(r["sample_index"]): float(r["f1"]) for r in csv.DictReader(fh)}
    tile, gap, label_w, head_h = 300, 14, 300, 62
    W = label_w + 3 * tile + 4 * gap
    H = head_h + len(ROWS) * (tile + gap)
    panel = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(panel)
    for k, title in enumerate(["After (B)", "Ground truth", "Prediction"]):
        x = label_w + gap + k * (tile + gap)
        d.text((x + tile // 2, head_h // 2), title, fill=INK, font=font(36, True), anchor="mm")
    for i, (figname, row, idx, verdict, desc) in enumerate(ROWS):
        src = Image.open(FIG / figname).convert("RGB")
        y0, y1 = ROW_Y[row]
        y = head_h + i * (tile + gap)
        colour = GREEN if verdict == "Success" else RED
        d.rectangle([0, y, 10, y + tile], fill=colour)
        # Large type: the panel is ~4.3 in wide on the slide. The short description
        # (desc) lives in the slide caption instead, to keep these labels readable.
        d.text((26, y + 62), verdict, fill=colour, font=font(50, True))
        d.text((26, y + 136), f"Tile {idx}", fill=INK, font=font(42))
        d.text((26, y + 200), f"F1 {f1[idx]:.3f}", fill=INK, font=font(44, True))
        for k, key in enumerate(("after", "truth", "pred")):
            x0, x1 = COL_X[key]
            crop = src.crop((x0 + 2, y0 + 2, x1 - 1, y1 - 1)).resize((tile, tile), Image.LANCZOS)
            panel.paste(crop, (label_w + gap + k * (tile + gap), y))
    panel.save(OUT, quality=92)
    print("wrote", OUT, panel.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
