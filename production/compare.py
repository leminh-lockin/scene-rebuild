"""Before/after contact sheet for two render directories.

    python -m production.compare --photo p.jpg --old olddir --new newdir \
        --views input,yaw-15,yaw15 -o before_after.png

Top row: the reference photo followed by the old render of each view.
Bottom row: the same photo followed by the new render of each view.
All cells are the same size; each carries a small readable label.

A missing render leaves a labelled grey placeholder so the sheet still lines up.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

CELL_W = 480          # width of every cell in pixels
LABEL_H = 22          # label strip height
PAD = 6               # gap between cells
BG = (24, 24, 24)
LABEL_BG = (0, 0, 0)
LABEL_FG = (240, 240, 240)
PLACEHOLDER = (70, 70, 70)


def _font():
    # A TrueType font keeps labels crisp; fall back to PIL's bitmap font.
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, 14)
        except OSError:
            continue
    return ImageFont.load_default()


def _load(path: Path | None, cell_w: int, cell_h: int) -> Image.Image:
    """Load and letterbox an image into a cell_w x cell_h frame."""
    frame = Image.new("RGB", (cell_w, cell_h), PLACEHOLDER)
    if path is None or not path.exists():
        return frame
    try:
        img = Image.open(path).convert("RGB")
    except OSError:
        return frame
    scale = min(cell_w / img.width, cell_h / img.height)
    nw, nh = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    frame.paste(img, ((cell_w - nw) // 2, (cell_h - nh) // 2))
    return frame


def _cell(image: Image.Image, label: str, font) -> Image.Image:
    """Stack a label strip under an image frame."""
    w, h = image.size
    cell = Image.new("RGB", (w, h + LABEL_H), LABEL_BG)
    cell.paste(image, (0, 0))
    draw = ImageDraw.Draw(cell)
    # Vertically centre the label text in its strip.
    bbox = draw.textbbox((0, 0), label, font=font)
    ty = h + (LABEL_H - (bbox[3] - bbox[1])) // 2 - bbox[1]
    draw.text((6, ty), label, fill=LABEL_FG, font=font)
    return cell


def _cell_size(photo: Path) -> tuple[int, int]:
    """Cell pixel size from the photo's aspect ratio (fallback 16:9)."""
    ar = 9 / 16
    if photo.exists():
        try:
            img = Image.open(photo)
            ar = img.height / img.width
        except OSError:
            pass
    return CELL_W, max(1, round(CELL_W * ar))


def build(photo: Path, old_dir: Path, new_dir: Path, views: list[str], out: Path) -> Path:
    font = _font()
    cell_w, cell_h = _cell_size(photo)
    full_h = cell_h + LABEL_H

    # Column layout: photo, then one column per view.
    columns = ["__photo__"] + views
    ncols = len(columns)

    sheet_w = ncols * cell_w + (ncols + 1) * PAD
    sheet_h = 2 * full_h + 3 * PAD
    sheet = Image.new("RGB", (sheet_w, sheet_h), BG)

    def place(col: int, row: int, cell: Image.Image):
        x = PAD + col * (cell_w + PAD)
        y = PAD + row * (full_h + PAD)
        sheet.paste(cell, (x, y))

    for row, (label_prefix, src_dir) in enumerate((("old", old_dir), ("new", new_dir))):
        for col, name in enumerate(columns):
            if name == "__photo__":
                img = _load(photo, cell_w, cell_h)
                label = "photo"
            else:
                img = _load(src_dir / f"{name}.png", cell_w, cell_h)
                label = f"{label_prefix}  {name}"
            place(col, row, _cell(img, label, font))

    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="production.compare")
    p.add_argument("--photo", required=True, type=Path)
    p.add_argument("--old", required=True, type=Path, help="old render directory")
    p.add_argument("--new", required=True, type=Path, help="new render directory")
    p.add_argument("--views", required=True, help="comma-separated view names")
    p.add_argument("-o", "--out", required=True, type=Path)
    args = p.parse_args(argv)

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    if not views:
        print("error: no views given", file=sys.stderr)
        return 2
    out = build(args.photo, args.old, args.new, views, args.out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
