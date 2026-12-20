#!/usr/bin/env python3
"""
Main-Body Single-Column Figure: Multi-Domain Native 1024^2 2D Zero-Pair Routes
(3.25 x 2.38 in, exact 1:1 ICML single-column width, Scheme D, 300 DPI).

3 brand-new 1024^2 domains x 4 columns = 12 crisp square tiles (ZERO overlap with other main-body figures):
  - Ocean Surfer:      GT | FLUX->W2.1 (29.9) | FLUX->DC-AE (26.0) | DC-AE->FLUX (25.1)
  - Orange Tulips:     GT | FLUX->W2.1 (35.8) | FLUX->SDXL  (26.2) | SD2.1->FLUX (29.2)
  - Embroidered Dress: GT | FLUX->W2.1 (29.0) | FLUX->DC-AE (24.5) | FLUX->SDXL  (25.2)
"""
from __future__ import annotations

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
G2D = HERE / "gallery_v85_staging/gallery_2d"
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INDIGO = "#364980"
SAGE = "#3D7A68"
INK = "#1A202C"
MUTED = "#5E6878"
RULE = "#D6DCE5"

ROWS = [
    ("Surfer", [
        ("p05_wave_surfer_gt_full.png", "GT (1024²)", MUTED, 0.65),
        ("p05_wave_surfer_flux1_to_wan21_full.png", "FL→W2.1 29.9", INDIGO, 1.1),
        ("p05_wave_surfer_flux1_to_dcae32_full.png", "FL→DC 26.0", SAGE, 1.1),
        ("p05_wave_surfer_dcae32_to_flux1_full.png", "DC→FL 25.1", INDIGO, 1.1),
    ]),
    ("Tulips", [
        ("p09_orange_tulips_gt_full.png", "GT (1024²)", MUTED, 0.65),
        ("p09_orange_tulips_flux1_to_wan21_full.png", "FL→W2.1 35.8", INDIGO, 1.1),
        ("p09_orange_tulips_flux1_to_sdxl_full.png", "FL→SDXL 26.2", SAGE, 1.1),
        ("p09_orange_tulips_sd21_to_flux1_full.png", "SD2→FL 29.2", INDIGO, 1.1),
    ]),
    ("Portrait", [
        ("p02_embroidered_dress_gt_full.png", "GT (1024²)", MUTED, 0.65),
        ("p02_embroidered_dress_flux1_to_wan21_full.png", "FL→W2.1 29.0", INDIGO, 1.1),
        ("p02_embroidered_dress_flux1_to_dcae32_full.png", "FL→DC 24.5", SAGE, 1.1),
        ("p02_embroidered_dress_flux1_to_sdxl_full.png", "FL→SDXL 25.2", INDIGO, 1.1),
    ]),
]


def main() -> None:
    fig = plt.figure(figsize=(3.25, 2.28), facecolor="#FFFFFF")
    gs = GridSpec(
        3, 4, figure=fig,
        wspace=0.045, hspace=0.20,
        left=0.062, right=0.996, top=0.935, bottom=0.010,
    )
    for r, (rlbl, items) in enumerate(ROWS):
        for c, (fname, title, col, lw) in enumerate(items):
            ax = fig.add_subplot(gs[r, c])
            im = Image.open(G2D / fname).convert("RGB")
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col if lw > 0.9 else RULE)
                sp.set_linewidth(lw)
            ax.set_title(
                title, fontsize=6.0,
                fontweight="bold" if lw > 0.9 else "normal",
                color=col if lw > 0.9 else MUTED,
                pad=2.4,
            )
            if c == 0:
                ax.set_ylabel(rlbl, fontsize=6.3, fontweight="bold", color=INK, labelpad=3.0)

    pdf = OUT / "fig_sc_2d_domains.pdf"
    png = OUT / "fig_sc_2d_domains.png"
    fig.savefig(pdf, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(png, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Saved {pdf} and {png}")


if __name__ == "__main__":
    main()
