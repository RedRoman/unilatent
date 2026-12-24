#!/usr/bin/env python3
"""
Expanded Double-Column Core Qualitative Audit (6.75 x 3.22 in, Scheme D, 300 DPI).
ZERO case overlap with Fig 1, Fig 3 (SC), Fig 4 (SC), Fig 8 (SC), or Fig 9 (DC)!

3 crisp rows spanning 8 mutually exclusive visual scenes (19 tiles):
  Row (a) — 2D 1024^2 High-Frequency 1:1 Pixel Crops:
    - Bakery Menu Numerals (4 tiles) + Shinjuku Night Neon Kanji (3 tiles)
  Row (b) — External Bright-Daylight InsAVE-4 Zero-Pair Video Transfers (3 pairs = 6 tiles):
    - Forest 00052 (H3->W2.1 29.4 dB) | Pool 00208 (LTX->W2.1 30.4 dB) | Train 00256 (H3->W2.1 32.2 dB)
  Row (c) — Unseen-to-Unseen & 32x Causal-Lag 480p Video Transfers (3 pairs = 6 tiles):
    - InsAVE House 00024 (W2.1->LTX-2.3) | Girl & Eggs (Unseen H3->W2.2*) | Reef Shark (LTX-2.3->W2.1)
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

ROW_A = [
    ("diag_bakery_menu_gt.png", "GT 1:1 (Menu)", MUTED, 0.7),
    ("diag_bakery_menu_flux_wan22.png", "FLUX → W2.2", INDIGO, 1.25),
    ("diag_bakery_menu_flux_sdxl.png", "FLUX → SDXL", INDIGO, 1.25),
    ("diag_bakery_menu_dcae_flux.png", "DC-AE → FLUX", INDIGO, 1.25),
    ("diag_shinjuku_signs_gt.png", "GT 1:1 (Neon)", MUTED, 0.7),
    ("diag_shinjuku_signs_flux_wan22.png", "FLUX → W2.2", INDIGO, 1.25),
    ("diag_shinjuku_signs_dcae_flux.png", "DC-AE → FLUX", INDIGO, 1.25),
]

ROW_B = [
    (STAGE / "insave4_multi/00052_minimax_h3_to_wan21_ours_f16.png", "Forest: H3→W2.1 (29.4)", SAGE, 1.25),
    (STAGE / "insave4_multi/00052_wan21_ora_f16.png", "W2.1 Oracle", MUTED, 0.7),
    (STAGE / "insave4_multi/00208_ltx23_to_wan21_ours_f16.png", "Pool: LTX→W2.1 (30.4)", SAGE, 1.25),
    (STAGE / "insave4_multi/00208_wan21_ora_f16.png", "W2.1 Oracle", MUTED, 0.7),
    (STAGE / "insave4_multi/00256_minimax_h3_to_wan21_ours_f16.png", "Train: H3→W2.1 (32.2)", SAGE, 1.25),
    (STAGE / "insave4_multi/00256_wan21_ora_f16.png", "W2.1 Oracle", MUTED, 0.7),
]

ROW_C = [
    (ASSETS / "diag_insave_house_w21_ltx23_ours.png", "House: W2.1→LTX-2.3", INDIGO, 1.25),
    (ASSETS / "diag_insave_house_w21_ltx23_oracle.png", "LTX-2.3 Oracle", MUTED, 0.7),
    (ASSETS / "diag_girl_eggs_h3_wan22_ours.png", "0-Shot: H3→W2.2†", INDIGO, 1.25),
    (ASSETS / "diag_girl_eggs_h3_wan22_oracle.png", "W2.2 Oracle", MUTED, 0.7),
    (STAGE / "temporal_3d/v10_reef_shark_ltx23_to_wan21_f16.png", "Shark: LTX→W2.1 (24.8)", INDIGO, 1.25),
    (STAGE / "temporal_3d/v10_reef_shark_wan21_ora_f16.png", "W2.1 Oracle", MUTED, 0.7),
]


def draw_tile(ax, img_path: Path, title: str, color: str, lw: float, target_aspect: float | None = None) -> None:
    im = Image.open(img_path).convert("RGB")
    if target_aspect is not None:
        w, h = im.size
        cur = w / h
        if cur < target_aspect:
            new_h = int(round(w / target_aspect))
            top = (h - new_h) // 2
            im = im.crop((0, top, w, top + new_h))
        elif cur > target_aspect:
            new_w = int(round(h * target_aspect))
            left = (w - new_w) // 2
            im = im.crop((left, 0, left + new_w, h))
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color if lw > 0.9 else RULE)
        sp.set_linewidth(lw)
    ax.set_title(
        title, fontsize=6.6,
        fontweight="bold" if lw > 0.9 else "normal",
        color=color if lw > 0.9 else MUTED,
        pad=2.1,
    )


def main() -> None:
    fig = plt.figure(figsize=(6.75, 2.86), facecolor="#FFFFFF")
    outer = GridSpec(
        3, 1, figure=fig,
        height_ratios=[1.22, 0.92, 0.92],
        hspace=0.44,
        left=0.002, right=0.998, top=0.918, bottom=0.008,
    )
    row_axes: list[list] = [[], [], []]

    # Row (a): 7 square 1:1 crops (4 Bakery + 3 Shinjuku)
    gs_a = outer[0].subgridspec(1, 2, width_ratios=[4.0, 3.0], wspace=0.042)
    gs_a1 = gs_a[0].subgridspec(1, 4, wspace=0.042)
    gs_a2 = gs_a[1].subgridspec(1, 3, wspace=0.052)
    for i in range(4):
        ax = fig.add_subplot(gs_a1[0, i])
        draw_tile(ax, ASSETS / ROW_A[i][0], ROW_A[i][1], ROW_A[i][2], ROW_A[i][3], target_aspect=1.0)
        row_axes[0].append(ax)
    for i in range(3):
        ax = fig.add_subplot(gs_a2[0, i])
        item = ROW_A[4 + i]
        draw_tile(ax, ASSETS / item[0], item[1], item[2], item[3], target_aspect=1.0)
        row_axes[0].append(ax)

    # Row (b) & Row (c): 3 pairs each = 6 tiles per row (16:9.18 aspect)
    for r_idx, row_data in [(1, ROW_B), (2, ROW_C)]:
        gs_r = outer[r_idx].subgridspec(1, 3, wspace=0.048)
        for p_idx in range(3):
            sub = gs_r[p_idx].subgridspec(1, 2, wspace=0.036)
            for k in range(2):
                item = row_data[p_idx * 2 + k]
                ax = fig.add_subplot(sub[0, k])
                draw_tile(ax, item[0], item[1], item[2], item[3], target_aspect=556.0 / 319.0)
                row_axes[r_idx].append(ax)

    fig.canvas.draw()
    headers = [
        "(a) Native 1024² Fine-Text & Neon 1:1 Pixel Crops Across Extreme 32×→8× & Cross-Modal Routes",
        "(b) External Bright-Daylight InsAVE-4 480p Video Transfers (Ours vs. Target Oracle; GT PSNR in dB)",
        "(c) Unseen-to-Unseen Two-Hop* & Asymmetric 32× Causal-Lag 480p Video Transfers (Ours vs. Target Oracle)",
    ]
    for idx, text in enumerate(headers):
        top_y = max(ax.get_position().y1 for ax in row_axes[idx])
        fig.text(
            0.002, top_y + 0.080,
            text, fontsize=7.8, fontweight="bold", color=INK, va="top",
        )

    pdf_path = OUT_DIR / "fig_qualitative.pdf"
    png_path = OUT_DIR / "fig_qualitative.png"
    fig.savefig(pdf_path, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
