#!/usr/bin/env python3
"""
Main-Body Single-Column Figure: Zero-Decode FlashDecoder (App 1) & UltraFlash 1K Video SR (App 2)
(3.25 x 1.98 in, exact 1:1 ICML single-column width, Scheme D, 300 DPI).

3 exclusive scenes across 3 compact rows = 12 crisp tiles (ZERO overlap with other main-body figures):
  Row 1 (App 1 FlashDecoder): Fashion Floral (H3 30.8 | HY 31.6 | LTX 29.4 | Flash Ora)
  Row 2 (App 2 1K Video SR):  Artisan Crafts (HY 38.0 | H3 33.9 | LTX 31.7 | 1K Ora)
  Row 3 (App 2 1K Video SR):  City Cranes    (HY 31.2 | H3 29.3 | LTX 26.9 | 1K Ora)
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
STAGE = HERE / "gallery_v85_staging"
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INDIGO = "#364980"
SAGE = "#3D7A68"
MUTED = "#5E6878"
RULE = "#D6DCE5"


def draw(ax, path: Path, title: str, col: str, lw: float) -> None:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    aspect = 1.62
    cur = w / h
    if cur < aspect:
        nh = int(round(w / aspect))
        top = (h - nh) // 2
        im = im.crop((0, top, w, top + nh))
    elif cur > aspect:
        nw = int(round(h * aspect))
        left = (w - nw) // 2
        im = im.crop((left, 0, left + nw, h))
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
        pad=2.2,
    )


def main() -> None:
    fig = plt.figure(figsize=(3.25, 1.74), facecolor="#FFFFFF")
    gs = GridSpec(
        3, 4, figure=fig,
        wspace=0.045, hspace=0.30,
        left=0.110, right=0.996, top=0.915, bottom=0.010,
    )
    rows = [
        ("App 1\nFlash", INDIGO, [
            (STAGE / "app1_flash/v02_fashion_floral_minimax_h3_flash_f16.png", "H3 30.8", INDIGO, 1.15),
            (STAGE / "app1_flash/v02_fashion_floral_hunyuan_flash_f16.png", "HY 31.6", INDIGO, 1.15),
            (STAGE / "app1_flash/v02_fashion_floral_ltx23_flash_f16.png", "LTX 29.4", INDIGO, 1.15),
            (STAGE / "app1_flash/v02_fashion_floral_flash_ora_f16.png", "Oracle", MUTED, 0.65),
        ]),
        ("App 2\n1K SR", SAGE, [
            (STAGE / "app2_1ksr/v12_artisan_crafts_hunyuan_1k_f16.png", "HY 38.0", SAGE, 1.15),
            (STAGE / "app2_1ksr/v12_artisan_crafts_minimax_h3_1k_f16.png", "H3 33.9", SAGE, 1.15),
            (STAGE / "app2_1ksr/v12_artisan_crafts_ltx23_1k_f16.png", "LTX 31.7", SAGE, 1.15),
            (STAGE / "app2_1ksr/v12_artisan_crafts_ora_1k_f16.png", "1K Ora", MUTED, 0.65),
        ]),
        ("App 2\n1K SR", SAGE, [
            (STAGE / "app2_1ksr/v04_city_cranes_hunyuan_1k_f16.png", "HY 31.2", SAGE, 1.15),
            (STAGE / "app2_1ksr/v04_city_cranes_minimax_h3_1k_f16.png", "H3 29.3", SAGE, 1.15),
            (STAGE / "app2_1ksr/v04_city_cranes_ltx23_1k_f16.png", "LTX 26.9", SAGE, 1.15),
            (STAGE / "app2_1ksr/v04_city_cranes_ora_1k_f16.png", "1K Ora", MUTED, 0.65),
        ]),
    ]
    for r, (rlbl, rcol, items) in enumerate(rows):
        for c, (p, title, col, lw) in enumerate(items):
            ax = fig.add_subplot(gs[r, c])
            draw(ax, p, title, col, lw)
            if c == 0:
                ax.set_ylabel(rlbl, fontsize=6.0, fontweight="bold", color=rcol, labelpad=3.2)

    pdf = OUT / "fig_sc_apps_125.pdf"
    png = OUT / "fig_sc_apps_125.png"
    fig.savefig(pdf, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(png, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Saved {pdf} and {png}")


if __name__ == "__main__":
    main()
