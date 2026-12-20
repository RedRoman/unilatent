#!/usr/bin/env python3
"""
Appendix Figure 8: Multi-Frame 3D Video Temporal Consistency (t = 0, 8, 16, 24, 32)
& Bright-Daylight InsAVE-4 Multi-Clip Gallery (Scheme D, 300 DPI).

Panel (a): 6 dynamic 480p curated videos x 6 columns (t=0, 8, 16, 24, 32 Ours + Target Oracle f16)
Panel (b): 3 bright-daylight InsAVE-4 clips (00052, 00208, 00256) Ours vs. Oracle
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
T3D = STAGE / "temporal_3d"
INS = STAGE / "insave4_multi"
OUT_DIR = HERE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INDIGO = "#364980"
SAGE = "#3D7A68"
INK = "#1A202C"
MUTED = "#5E6878"
RULE = "#D6DCE5"

ROWS_3D = [
    ("v06_desert_moto", "minimax_h3", "wan21", "H3 → W2.1\n31.3 dB", INDIGO),
    ("v09_playful_puppy", "minimax_h3", "hunyuan", "H3 → HY*\n33.3 dB", SAGE),
    ("v08_track_athletes", "minimax_h3", "wan22", "H3 → W2.2*\n30.6 dB", SAGE),
    ("v10_reef_shark", "ltx23", "wan21", "LTX → W2.1\n24.8 dB", INDIGO),
    ("v13_harbor_boats", "wan21", "ltx23", "W2.1 → LTX\n31.8 dB", INDIGO),
    ("v11_ocean_waves", "cogvideox", "wan21", "Cog → W2.1\n27.3 dB", INDIGO),
]

INS_ITEMS = [
    ("00052_minimax_h3_to_wan21_ours_f16.png", "Forest: H3→W2.1 (29.4)", INDIGO, 1.15),
    ("00052_wan21_ora_f16.png", "W2.1 Oracle", MUTED, 0.7),
    ("00208_ltx23_to_wan21_ours_f16.png", "Pool: LTX→W2.1 (30.4)", INDIGO, 1.15),
    ("00208_wan21_ora_f16.png", "W2.1 Oracle", MUTED, 0.7),
    ("00256_minimax_h3_to_wan21_ours_f16.png", "Train: H3→W2.1 (32.2)", INDIGO, 1.15),
    ("00256_wan21_ora_f16.png", "W2.1 Oracle", MUTED, 0.7),
]


def draw_im(ax, path: Path, color: str, lw: float) -> None:
    im = Image.open(path).convert("RGB")
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color if lw > 0.9 else RULE)
        sp.set_linewidth(lw)


def main() -> None:
    fig = plt.figure(figsize=(6.75, 5.45), facecolor="#FFFFFF")
    outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[6.0, 1.18],
        hspace=0.18,
        left=0.072, right=0.994, top=0.938, bottom=0.015,
    )

    gs_a = outer[0].subgridspec(6, 6, wspace=0.038, hspace=0.095)
    col_titles = ["t = 0", "t = 8", "t = 16", "t = 24", "t = 32", "Target Oracle (t=16)"]
    frames = [0, 8, 16, 24, 32]
    for r, (cname, src, tgt, rlbl, rcol) in enumerate(ROWS_3D):
        for c in range(6):
            ax = fig.add_subplot(gs_a[r, c])
            if c < 5:
                p = T3D / f"{cname}_{src}_to_{tgt}_f{frames[c]:02d}.png"
                draw_im(ax, p, rcol, 1.05)
            else:
                p = T3D / f"{cname}_{tgt}_ora_f16.png"
                draw_im(ax, p, MUTED, 0.7)
            if r == 0:
                ax.set_title(
                    col_titles[c], fontsize=7.2,
                    fontweight="bold" if c < 5 else "normal",
                    color=INK if c < 5 else MUTED, pad=3.5,
                )
            if c == 0:
                ax.set_ylabel(rlbl, fontsize=6.5, fontweight="bold", color=rcol, labelpad=4.0)

    gs_b = outer[1].subgridspec(1, 3, wspace=0.055)
    for p_idx in range(3):
        sub = gs_b[p_idx].subgridspec(1, 2, wspace=0.035)
        for k in range(2):
            fname, title, col, lw = INS_ITEMS[p_idx * 2 + k]
            ax = fig.add_subplot(sub[0, k])
            draw_im(ax, INS / fname, col, lw)
            ax.set_title(
                title, fontsize=6.4,
                fontweight="bold" if lw > 0.9 else "normal",
                color=col if lw > 0.9 else MUTED, pad=3.0,
            )

    fig.text(
        0.010, 0.985,
        "(a) Multi-Frame 480p Temporal Filmstrips Across 6 Heterogeneous 3D Routes (*Zero-Shot 2-Hop)",
        fontsize=8.1, fontweight="bold", color=INK, va="top",
    )
    fig.text(
        0.010, 0.192,
        "(b) External Bright-Daylight InsAVE-4 Multi-Clip Generalization (Ours vs. Target Oracle, t = 16)",
        fontsize=8.1, fontweight="bold", color=INK, va="top",
    )

    pdf_path = OUT_DIR / "fig_app_3d_temporal.pdf"
    png_path = OUT_DIR / "fig_app_3d_temporal.png"
    fig.savefig(pdf_path, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
