#!/usr/bin/env python3
"""
Expanded Double-Column Downstream Generative & Editing Ecosystem Showcase (Apps 2 [Gen], 3A/3B, 4A/4B)
(6.75 x 2.38 in, Scheme D, 300 DPI).
ZERO case overlap with Fig 1, Fig 3 (SC), Fig 4 (SC), Fig 5 (SC), Fig 7 (DC), or Fig 9 (SC)!

2 rich, spacious rows spanning 7 mutually exclusive scenes (14 large tiles):
  Row (a) — Apps 2 [Gen] & 3: Frozen 1K SR [Gen] & Frozen 5B Wan 2.2 TI2V-5B I2V / V2V (4 pairs = 8 tiles):
    - App 2 [Gen] 1K SR (Basket) | App 3A 5B I2V (Breeze Car) | App 3B [Enc] 5B V2V (Car 34.5) | App 3B [Gen] 5B V2V (Sneaker)
  Row (b) — App 4A/4B Frozen SDXL 1024^2 SDEdit & Masked Inpainting (3 large wide pairs = 6 tiles):
    - Cappadocia Ghibli SDEdit | Winter Red Bridge Oil SDEdit | Fjord Bridge Yacht Inpaint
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
ASSETS = HERE / "teaser_assets"
STAGE = HERE / "gallery_v85_staging"
OUT_DIR = HERE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INDIGO = "#364980"
SAGE = "#3D7A68"
INK = "#1A202C"
MUTED = "#5E6878"
RULE = "#D6DCE5"


def draw_tile(ax, path: Path, title: str, color: str, lw: float, aspect: float, trim_tb: int = 0) -> None:
    im = Image.open(path).convert("RGB")
    if trim_tb > 0:
        im = im.crop((0, trim_tb, im.width, im.height - trim_tb))
    w, h = im.size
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
        sp.set_edgecolor(color if lw > 0.9 else RULE)
        sp.set_linewidth(lw)
    ax.set_title(
        title, fontsize=6.4,
        fontweight="bold" if lw > 0.9 else "normal",
        color=color if lw > 0.9 else MUTED,
        pad=2.2,
    )


def main() -> None:
    fig = plt.figure(figsize=(6.75, 2.00), facecolor="#FFFFFF")
    outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[0.92, 1.10],
        hspace=0.34,
        left=0.002, right=0.998, top=0.880, bottom=0.010,
    )
    row_axes: list[list] = [[], []]

    # Row (a): Apps 2 & 3 (4 pairs = 8 tiles, aspect 1.45)
    row_a = [
        (ASSETS / "diag_gen_h3_1ksr_ours.png", "App 2: 1K SR [Gen]", SAGE, 1.25, 0),
        (ASSETS / "diag_gen_h3_1ksr_pixelrt.png", "PixelRT Ref.", MUTED, 0.7, 0),
        (ASSETS / "app3a_breeze_ours.png", "App 3A: 5B I2V", INDIGO, 1.25, 4),
        (ASSETS / "app3a_breeze_oracle.png", "5B Oracle", MUTED, 0.7, 4),
        (ASSETS / "app3b_car_ours.png", "App 3B [Enc]: 34.5", SAGE, 1.25, 4),
        (ASSETS / "app3b_car_pixelrt.png", "PixelRT Ref.", MUTED, 0.7, 4),
        (ASSETS / "app3b_sneaker_ours.png", "App 3B [Gen]: 5B", SAGE, 1.25, 6),
        (ASSETS / "app3b_sneaker_pixelrt.png", "PixelRT Ref.", MUTED, 0.7, 6),
    ]
    gs_a = outer[0].subgridspec(1, 4, wspace=0.052)
    for g in range(4):
        sub = gs_a[g].subgridspec(1, 2, wspace=0.036)
        for k in range(2):
            p, lbl, col, lw, trim = row_a[g * 2 + k]
            ax = fig.add_subplot(sub[0, k])
            draw_tile(ax, p, lbl, col, lw, aspect=1.45, trim_tb=trim)
            row_axes[0].append(ax)

    # Row (b): App 4A/4B Frozen SDXL 1024^2 SDEdit & Inpainting (3 large pairs = 6 tiles, aspect 1.48)
    row_b = [
        (STAGE / "app4_sdxl/p15_cappadocia_balloons_flux_to_sdxl_sdedit.png", "App 4A: Ghibli SDEdit", INDIGO, 1.25),
        (STAGE / "app4_sdxl/p15_cappadocia_balloons_pixelrt_sdedit.png", "PixelRT Ref.", MUTED, 0.7),
        (STAGE / "app4_sdxl/p03_red_bridge_flux_to_sdxl_sdedit.png", "App 4A: Oil-Paint SDEdit", INDIGO, 1.25),
        (STAGE / "app4_sdxl/p03_red_bridge_pixelrt_sdedit.png", "PixelRT Ref.", MUTED, 0.7),
        (STAGE / "app4_sdxl/p04_fjord_bridge_flux_to_sdxl_inpaint.png", "App 4B: Yacht Inpaint", SAGE, 1.25),
        (STAGE / "app4_sdxl/p04_fjord_bridge_pixelrt_inpaint.png", "PixelRT Ref.", MUTED, 0.7),
    ]
    gs_b = outer[1].subgridspec(1, 3, wspace=0.048)
    for g in range(3):
        sub = gs_b[g].subgridspec(1, 2, wspace=0.036)
        for k in range(2):
            p, lbl, col, lw = row_b[g * 2 + k]
            ax = fig.add_subplot(sub[0, k])
            draw_tile(ax, p, lbl, col, lw, aspect=1.48)
            row_axes[1].append(ax)

    fig.canvas.draw()
    headers = [
        "(a) Frozen 1K SR [Gen] (App 2) & Frozen 5B Wan 2.2 TI2V-5B I2V / V2V on Encoded & 28-Step H3-DiT [Gen] Latents (App 3)",
        "(b) Frozen SDXL 1024² Zero-Decode Stylization SDEdit & Masked Inpainting (Apps 4A & 4B: FLUX.1→SDXL vs. PixelRT)",
    ]
    for idx, text in enumerate(headers):
        top_y = max(ax.get_position().y1 for ax in row_axes[idx])
        fig.text(
            0.002, top_y + 0.112,
            text, fontsize=7.8, fontweight="bold", color=INK, va="top",
        )

    pdf_path = OUT_DIR / "fig_ecosystem.pdf"
    png_path = OUT_DIR / "fig_ecosystem.png"
    fig.savefig(pdf_path, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
