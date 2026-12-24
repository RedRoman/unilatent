#!/usr/bin/env python3
"""
Appendix Figure 9: Comprehensive Zero-Decode Downstream Ecosystem Gallery (Apps 1-6)
(6.75 x 6.35 in, Scheme D, 300 DPI).

5 rows x 6-8 tiles = 38 crisp visual outputs spanning all six zero-decode applications:
  (a) App 1: 23 MB FlashDecoder (1.8x faster) on Fashion Floral & Harbor Boats
  (b) App 2: Frozen UltraFlash 1K Video SR on Artisan Crafts & City Cranes
  (c) App 3: Frozen 5B Wan 2.2 TI2V-5B (App 3A I2V Breeze + App 3B V2V [Enc] Car & [Gen] Basket)
  (d) App 4A SDXL Oil Edit (Winter Bridge) + App 5A 8x 2D & App 5B 4x 3D Zero-Decode Compression
  (e) App 6: Additional Exclusive Native U-Compositing Pairs (3D+3D Shark+Floral & 2D+3D Balloons+Beach)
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


def draw_tile(
    ax, path: Path, title: str, color: str, lw: float, aspect: float,
    trim_tb: int = 0, v_anchor: float = 0.5,
) -> None:
    im = Image.open(path).convert("RGB")
    if trim_tb > 0:
        im = im.crop((0, trim_tb, im.width, im.height - trim_tb))
    w, h = im.size
    cur = w / h
    if cur < aspect:
        nh = int(round(w / aspect))
        top = int(round((h - nh) * v_anchor))
        top = max(0, min(h - nh, top))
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
        title, fontsize=6.0,
        fontweight="bold" if lw > 0.9 else "normal",
        color=color if lw > 0.9 else MUTED,
        pad=2.5,
    )


def main() -> None:
    fig = plt.figure(figsize=(6.75, 4.90), facecolor="#FFFFFF")
    outer = GridSpec(
        5, 1, figure=fig,
        height_ratios=[1.0, 1.0, 1.12, 1.15, 1.0],
        hspace=0.44,
        left=0.006, right=0.994, top=0.935, bottom=0.010,
    )

    row_axes: list[list] = [[], [], [], [], []]

    # Row (a): App 1 FlashDecoder (2 scenes x 4 tiles = 8 tiles, aspect 1.62)
    row_a = [
        (STAGE / "app1_flash/v02_fashion_floral_minimax_h3_flash_f16.png", "H3→Flash 30.8", INDIGO, 1.2),
        (STAGE / "app1_flash/v02_fashion_floral_hunyuan_flash_f16.png", "HY→Flash 31.6", INDIGO, 1.2),
        (STAGE / "app1_flash/v02_fashion_floral_ltx23_flash_f16.png", "LTX→Flash 29.4", INDIGO, 1.2),
        (STAGE / "app1_flash/v02_fashion_floral_flash_ora_f16.png", "Flash Oracle", MUTED, 0.7),
        (STAGE / "app1_flash/v13_harbor_boats_minimax_h3_flash_f16.png", "H3→Flash 32.5", INDIGO, 1.2),
        (STAGE / "app1_flash/v13_harbor_boats_hunyuan_flash_f16.png", "HY→Flash 33.9", INDIGO, 1.2),
        (STAGE / "app1_flash/v13_harbor_boats_ltx23_flash_f16.png", "LTX→Flash 32.3", INDIGO, 1.2),
        (STAGE / "app1_flash/v13_harbor_boats_flash_ora_f16.png", "Flash Oracle", MUTED, 0.7),
    ]
    gs_a = outer[0].subgridspec(1, 2, wspace=0.048)
    for g in range(2):
        sub = gs_a[g].subgridspec(1, 4, wspace=0.032)
        for k in range(4):
            p, lbl, col, lw = row_a[g * 4 + k]
            ax = fig.add_subplot(sub[0, k])
            draw_tile(ax, p, lbl, col, lw, aspect=1.62)
            row_axes[0].append(ax)

    # Row (b): App 2 UltraFlash 1K SR [Enc] (2 scenes x 4 tiles = 8 tiles, aspect 1.62)
    row_b = [
        (STAGE / "app2_1ksr/v12_artisan_crafts_hunyuan_1k_f16.png", "HY→1K 38.0", SAGE, 1.2),
        (STAGE / "app2_1ksr/v12_artisan_crafts_minimax_h3_1k_f16.png", "H3→1K 33.9", SAGE, 1.2),
        (STAGE / "app2_1ksr/v12_artisan_crafts_ltx23_1k_f16.png", "LTX→1K 31.7", SAGE, 1.2),
        (STAGE / "app2_1ksr/v12_artisan_crafts_ora_1k_f16.png", "1K Oracle", MUTED, 0.7),
        (STAGE / "app2_1ksr/v04_city_cranes_hunyuan_1k_f16.png", "HY→1K 31.2", SAGE, 1.2),
        (STAGE / "app2_1ksr/v04_city_cranes_minimax_h3_1k_f16.png", "H3→1K 29.3", SAGE, 1.2),
        (STAGE / "app2_1ksr/v04_city_cranes_ltx23_1k_f16.png", "LTX→1K 26.9", SAGE, 1.2),
        (STAGE / "app2_1ksr/v04_city_cranes_ora_1k_f16.png", "1K Oracle", MUTED, 0.7),
    ]
    gs_b = outer[1].subgridspec(1, 2, wspace=0.048)
    for g in range(2):
        sub = gs_b[g].subgridspec(1, 4, wspace=0.032)
        for k in range(4):
            p, lbl, col, lw = row_b[g * 4 + k]
            ax = fig.add_subplot(sub[0, k])
            draw_tile(ax, p, lbl, col, lw, aspect=1.62)
            row_axes[1].append(ax)

    # Row (c): App 3 Frozen 5B Wan 2.2 TI2V-5B (3 wide cinema pairs = 6 tiles, aspect 1.82)
    row_c = [
        (ASSETS / "app3a_breeze_ours.png", "App 3A: FLUX→5B I2V", INDIGO, 1.25, 4),
        (ASSETS / "app3a_breeze_oracle.png", "Wan 2.2 I2V Oracle", MUTED, 0.7, 4),
        (ASSETS / "app3b_car_ours.png", "App 3B [Enc]: 34.5 dB", SAGE, 1.25, 4),
        (ASSETS / "app3b_car_pixelrt.png", "PixelRT Ref.", MUTED, 0.7, 4),
        (ASSETS / "app3b_basket_ours.png", "App 3B [Gen]: H3-DiT", SAGE, 1.25, 6),
        (ASSETS / "app3b_basket_pixelrt.png", "PixelRT Ref.", MUTED, 0.7, 6),
    ]
    gs_c = outer[2].subgridspec(1, 3, wspace=0.052)
    for g in range(3):
        sub = gs_c[g].subgridspec(1, 2, wspace=0.032)
        for k in range(2):
            p, lbl, col, lw, tr = row_c[g * 2 + k]
            ax = fig.add_subplot(sub[0, k])
            draw_tile(ax, p, lbl, col, lw, aspect=1.82, trim_tb=tr)
            row_axes[2].append(ax)

    # Row (d): App 4A SDXL Oil Edit + App 5A 8x 2D & App 5B 4x 3D Compression (4 pairs = 8 tiles)
    row_d = [
        (STAGE / "app4_sdxl/p03_red_bridge_flux_to_sdxl_sdedit.png", "SDXL Oil Edit", INDIGO, 1.2, 0.5),
        (STAGE / "app4_sdxl/p03_red_bridge_pixelrt_sdedit.png", "PixelRT Ref.", MUTED, 0.7, 0.5),
        (STAGE / "app5a_2d/p06_camel_caravan_ours_8x.png", "8× 2D (25.7)", SAGE, 1.2, 0.92),
        (STAGE / "app5a_2d/p06_camel_caravan_gt.png", "GT (Caravan)", MUTED, 0.7, 0.92),
        (STAGE / "app5a_2d/p10_blue_glacier_ours_8x.png", "8× 2D (24.7)", SAGE, 1.2, 0.55),
        (STAGE / "app5a_2d/p10_blue_glacier_gt.png", "GT (Glacier)", MUTED, 0.7, 0.55),
        (STAGE / "app5b_3d/v07_ours_4x_f16.png", "4× 3D (35.0)", INDIGO, 1.2, 0.5),
        (STAGE / "app5b_3d/v07_ora_f16.png", "W2.1 Oracle", MUTED, 0.7, 0.5),
    ]
    gs_d = outer[3].subgridspec(1, 4, wspace=0.048)
    for g in range(4):
        sub = gs_d[g].subgridspec(1, 2, wspace=0.032)
        for k in range(2):
            p, lbl, col, lw, va = row_d[g * 2 + k]
            ax = fig.add_subplot(sub[0, k])
            draw_tile(ax, p, lbl, col, lw, aspect=1.28, v_anchor=va)
            row_axes[3].append(ax)

    # Row (e): App 6 Additional Native U-Compositing (2 quadruplets = 8 tiles, aspect 1.62)
    row_e = [
        (STAGE / "app6_u_comp/3d_hy_shark_plus_ltx_floral_srcA.png", "Src A (3D HY)", MUTED, 0.7),
        (STAGE / "app6_u_comp/3d_hy_shark_plus_ltx_floral_srcB.png", "Src B (3D LTX)", MUTED, 0.7),
        (STAGE / "app6_u_comp/3d_hy_shark_plus_ltx_floral_ours_u.png", "U-Comp 26.8", INDIGO, 1.3),
        (STAGE / "app6_u_comp/3d_hy_shark_plus_ltx_floral_pixel_ref.png", "Pixel Ref.", MUTED, 0.7),
        (STAGE / "app6_u_comp/cm_balloons_on_beach_src2d.png", "Src 2D (FLUX)", MUTED, 0.7),
        (STAGE / "app6_u_comp/cm_balloons_on_beach_src3d.png", "Src 3D (W2.1)", MUTED, 0.7),
        (STAGE / "app6_u_comp/cm_balloons_on_beach_ours_u.png", "2D+3D 22.5", SAGE, 1.3),
        (STAGE / "app6_u_comp/cm_balloons_on_beach_pixel_ref.png", "Pixel Ref.", MUTED, 0.7),
    ]
    gs_e = outer[4].subgridspec(1, 2, wspace=0.048)
    for g in range(2):
        sub = gs_e[g].subgridspec(1, 4, wspace=0.032)
        for k in range(4):
            p, lbl, col, lw = row_e[g * 4 + k]
            ax = fig.add_subplot(sub[0, k])
            draw_tile(ax, p, lbl, col, lw, aspect=1.62)
            row_axes[4].append(ax)

    fig.canvas.draw()
    headers = [
        "(a) App 1: Pixel-Free 23 MB FlashDecoder (Edge Holds 23 MB Only; 2.66× e2e H3; PSNR vs. Oracle)",
        "(b) App 2: Pixel-Free Frozen UltraFlash 1K Video Super-Resolution (PSNR vs. Wan 2.1 1K Oracle in dB)",
        "(c) App 3: Frozen 5B Video Generation (Wan 2.2 TI2V-5B I2V & V2V on Encoded & Genuine 28-Step H3-DiT Latents)",
        "(d) App 4A Frozen SDXL 1024² Oil-Painting SDEdit & App 5 Pixel-Free Latent Compression (8× 2D & 4× 3D)",
        "(e) App 6: Additional Exclusive Native U-Compositing Pairs (3D+3D Hunyuan+LTX-2.3 & 2D+3D FLUX+Wan 2.1)",
    ]
    for idx, text in enumerate(headers):
        top_y = max(ax.get_position().y1 for ax in row_axes[idx])
        fig.text(
            0.006, top_y + 0.056,
            text, fontsize=7.6, fontweight="bold", color=INK, va="top",
        )

    pdf_path = OUT_DIR / "fig_app_ecosystem.pdf"
    png_path = OUT_DIR / "fig_app_ecosystem.png"
    fig.savefig(pdf_path, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
