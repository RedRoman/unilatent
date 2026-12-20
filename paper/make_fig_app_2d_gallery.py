#!/usr/bin/env python3
"""
Appendix Figure 7: Multi-Domain Native 1024^2 2D Cross-VAE Visual Gallery (Scheme D, 300 DPI)
6 completely disjoint high-aesthetic visual domains (ZERO reuse with Fig. 1 Teaser or Fig. 5):
  1. Rainbow Parrots (Wildlife plumage)
  2. Ocean Barrel Surfer (Dynamic water spray)
  3. Cappadocia Balloons (Aerial landscape & fine ridges)
  4. Orange Tulips (Botanical macro color)
  5. Snowy Red Bridge (Architecture & water reflections)
  6. Embroidered Dress (Editorial portrait & textile)
Columns: Full Scene (GT) | GT Detail | FLUX->W2.1 | FLUX->DC-AE 32x | FLUX->SDXL | DC-AE 32x->FLUX | SD 2.1->FLUX
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

HERE = Path(__file__).resolve().parent
STAGE = HERE / "gallery_v85_staging"
G2 = STAGE / "gallery_2d"
OUT_DIR = HERE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INDIGO = "#364980"
SAGE = "#3D7A68"
INK = "#1A202C"
MUTED = "#5E6878"
RULE = "#D6DCE5"

META = json.loads((STAGE / "meta_2d.json").read_text())["gallery_2d_1024"]

# (stem, row_label, crop_mode: 'native' uses 384x384 _crop.png; (x0,y0,sz) crops from 640x640 _full.png)
SCENES = [
    ("p07_rainbow_parrots", "Parrots", "native"),
    ("p05_wave_surfer", "Surfer", "native"),
    ("p15_cappadocia_balloons", "Balloons", "native"),
    ("p09_orange_tulips", "Tulips", "native"),
    ("p03_red_bridge", "Red Bridge", (210, 120, 380)),
    ("p02_embroidered_dress", "Portrait", (110, 40, 390)),
]

COLS = [
    ("gt_full", "Input 1024²", MUTED, 0.7),
    ("gt_det", "GT Detail", MUTED, 0.7),
    ("flux1_to_wan21", "FLUX → W2.1", SAGE, 1.15),
    ("flux1_to_dcae32", "FLUX → DC-AE", INDIGO, 1.15),
    ("flux1_to_sdxl", "FLUX → SDXL", INDIGO, 1.15),
    ("dcae32_to_flux1", "DC-AE → FLUX", INDIGO, 1.15),
    ("sd21_to_flux1", "SD 2.1 → FLUX", INDIGO, 1.15),
]


def load_tile(stem: str, col_key: str, crop_mode) -> Image.Image:
    if col_key == "gt_full":
        return Image.open(G2 / f"{stem}_gt_full.png").convert("RGB")
    if col_key == "gt_det":
        if crop_mode == "native":
            return Image.open(G2 / f"{stem}_gt_crop.png").convert("RGB")
        im = Image.open(G2 / f"{stem}_gt_full.png").convert("RGB")
        x0, y0, sz = crop_mode
        return im.crop((x0, y0, x0 + sz, y0 + sz))
    if crop_mode == "native":
        return Image.open(G2 / f"{stem}_{col_key}_crop.png").convert("RGB")
    im = Image.open(G2 / f"{stem}_{col_key}_full.png").convert("RGB")
    x0, y0, sz = crop_mode
    return im.crop((x0, y0, x0 + sz, y0 + sz))


def main() -> None:
    fig = plt.figure(figsize=(6.75, 6.20), facecolor="#FFFFFF")
    gs = GridSpec(
        len(SCENES), len(COLS), figure=fig,
        wspace=0.055, hspace=0.19,
        left=0.042, right=0.994, top=0.945, bottom=0.028,
    )

    for r, (stem, rlbl, crop_mode) in enumerate(SCENES):
        for c, (ckey, clbl, color, lw) in enumerate(COLS):
            ax = fig.add_subplot(gs[r, c])
            im = load_tile(stem, ckey, crop_mode)
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(color if lw > 0.9 else RULE)
                sp.set_linewidth(lw)
            if r == 0:
                ax.set_title(
                    clbl, fontsize=7.4,
                    fontweight="bold" if lw > 0.9 else "normal",
                    color=color if lw > 0.9 else INK,
                    pad=4.5,
                )
            if c == 0:
                ax.set_ylabel(rlbl, fontsize=7.4, fontweight="bold", color=INK, labelpad=4.5)
            if c >= 2:
                rkey = ckey.replace("_to_", "->")
                m = META[stem]["routes"][rkey]
                ax.set_xlabel(
                    f"{m['psnr']:.1f} dB / .{int(round(m['lpips']*1000)):03d}",
                    fontsize=6.2, color=MUTED, labelpad=2.0,
                )

    pdf_path = OUT_DIR / "fig_app_2d_gallery.pdf"
    png_path = OUT_DIR / "fig_app_2d_gallery.png"
    fig.savefig(pdf_path, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
