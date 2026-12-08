"""Slide-ready figures (dark background, labelled rows) from the saved results.

  python recon/slide_figs.py nerf|mvs|gs|compare
Each method's test/ (or depth/) images are stored as [photo | render | depth] side by side.
"""
import os, sys, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = os.path.join(os.path.dirname(__file__), "..", os.environ.get("MS_RESULTS", "results_qutub"))
OUT = os.path.join(R, "slides"); os.makedirs(OUT, exist_ok=True)
BG = (17, 17, 17); FG = (235, 235, 235); MUTED = (160, 160, 160)
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"; FONTB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


def thirds(path):
    im = Image.open(path).convert("RGB"); w = im.width // 3
    return [im.crop((k * w, 0, (k + 1) * w, im.height)) for k in range(3)]


def grid(cols, row_labels, cell_h=420, gap=14, label_w=230, out=None):
    """cols: list of columns, each a list of PIL images (one per row)."""
    widths = [int(c[0].width * cell_h / c[0].height) for c in cols]
    W = label_w + sum(widths) + gap * (len(cols) + 1)
    H = len(row_labels) * cell_h + gap * (len(row_labels) + 1)
    canvas = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(canvas)
    for r, lab in enumerate(row_labels):
        y = gap + r * (cell_h + gap)
        d.text((gap, y + cell_h // 2), lab, fill=FG, font=font(30, True), anchor="lm", spacing=6)
        x = label_w + gap
        for c, col in enumerate(cols):
            canvas.paste(col[r].resize((widths[c], cell_h), Image.LANCZOS), (x, y)); x += widths[c] + gap
    canvas.save(out, quality=92); print(out, canvas.size)


def pick_portrait(files, n):
    sel = []
    for f in files:
        im = Image.open(f)
        if im.height > im.width / 3 * 1.05: sel.append(f)
        if len(sel) == n: break
    return sel


def method_fig(name, sub, labels, ids=None, n=4):
    files = sorted(glob.glob(os.path.join(R, name, sub, "*.jpg")))
    if ids: files = [f for f in files if os.path.basename(f)[:3] in ids]
    files = pick_portrait(files, n) if not ids else files
    print("ids", [os.path.basename(f)[:3] for f in files])
    cols = [thirds(f) for f in files]
    grid(cols, labels, out=os.path.join(OUT, f"{name}_examples.jpg"))


if __name__ == "__main__":
    what = sys.argv[1]
    ids = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    if what == "nerf":
        method_fig("nerf", "test", ["Real photo\n(held out)", "NeRF", "NeRF depth"], ids)
    elif what == "gs":
        method_fig("gs", "test", ["Real photo\n(held out)", "Gaussian\nsplatting", "Splat depth"], ids)
    elif what == "mvs":
        method_fig("mvs", "depth", ["Photo", "Raw\nplane-sweep", "After\nconsistency\nfilter"], ids)
    elif what == "compare":
        # same held-out views across NeRF / GS (photo | NeRF | GS)
        cols = []
        for i in ids:
            p, nf, _ = thirds(os.path.join(R, "nerf", "test", f"{i}.jpg"))
            _, g, _ = thirds(os.path.join(R, "gs", "test", f"{i}.jpg"))
            cols.append([p, nf, g.resize(nf.size)])
        grid(cols, ["Real photo\n(held out)", "NeRF", "Gaussian\nsplatting"], out=os.path.join(OUT, "nerf_vs_gs.jpg"))
