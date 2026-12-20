#!/usr/bin/env python3
"""
Main-Body Single-Column Figure: Native U-Compositing (App 6) & 8x 2D Latent Compression (App 5A)
(3.25 x 2.15 in, exact 1:1 ICML single-column width, Scheme D, 300 DPI).

4 exclusive scenes across 3 compact rows = 12 crisp tiles (ZERO overlap with other main-body figures):
  Row 1 (3D+3D in U):   H3 Beach + W2.1 Moto (Src A | Src B | Native U | Pixel Ref)
  Row 2 (2D+3D in U):   FLUX Parrots + W2.1 Highway (Src 2D | Src 3D | 2D+3D U | Pixel Ref)
  Row 3 (8x 2D Comp):   Desert Caravan (8x 25.7 | GT) & Blue Glacier (8x 24.7 | GT)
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
INK = "#1A202C"
MUTED = "#5E6878"
RULE = "#D6DCE5"


def draw(ax, path: Path, title: str, col: str, lw: float, aspect: float, v_anchor: float = 0.5) -> None:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    cur = w / h
    if cur < aspect:
        nh = int(round(w / aspect))
        top = max(0, min(h - nh, int(round((h - nh) * v_anchor))))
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
    fig = plt.figure(figsize=(3.25, 1.84), facecolor="#FFFFFF")
    gs = GridSpec(
        3, 4, figure=fig,
        wspace=0.045, hspace=0.30,
        left=0.110, right=0.996, top=0.920, bottom=0.010,
    )
    rows = [
        ("3D+3D\nin U", 1.60, [
            (STAGE / "app6_u_comp/3d_h3_beach_plus_w21_moto_srcA.png", "Src (H3)", MUTED, 0.65, 0.5),
            (STAGE / "app6_u_comp/3d_h3_beach_plus_w21_moto_srcB.png", "Src (W2.1)", MUTED, 0.65, 0.5),
            (STAGE / "app6_u_comp/3d_h3_beach_plus_w21_moto_ours_u.png", "U-Comp", INDIGO, 1.25, 0.5),
            (STAGE / "app6_u_comp/3d_h3_beach_plus_w21_moto_pixel_ref.png", "Pixel Ref", MUTED, 0.65, 0.5),
        ]),
        ("2D+3D\nin U", 1.60, [
            (STAGE / "app6_u_comp/cm_parrots_on_highway_src2d.png", "2D (FLUX)", MUTED, 0.65, 0.5),
            (STAGE / "app6_u_comp/cm_parrots_on_highway_src3d.png", "3D (W2.1)", MUTED, 0.65, 0.5),
            (STAGE / "app6_u_comp/cm_parrots_on_highway_ours_u.png", "2D+3D U", SAGE, 1.25, 0.5),
            (STAGE / "app6_u_comp/cm_parrots_on_highway_pixel_ref.png", "Pixel Ref", MUTED, 0.65, 0.5),
        ]),
        ("App 5A\n8× 2D", 1.50, [
            (STAGE / "app5a_2d/p06_camel_caravan_ours_8x.png", "8× 25.7", INDIGO, 1.15, 0.90),
            (STAGE / "app5a_2d/p06_camel_caravan_gt.png", "GT", MUTED, 0.65, 0.90),
            (STAGE / "app5a_2d/p10_blue_glacier_ours_8x.png", "8× 24.7", INDIGO, 1.15, 0.55),
            (STAGE / "app5a_2d/p10_blue_glacier_gt.png", "GT", MUTED, 0.65, 0.55),
        ]),
    ]
    for r, (rlbl, asp, items) in enumerate(rows):
        for c, (p, title, col, lw, va) in enumerate(items):
            ax = fig.add_subplot(gs[r, c])
            draw(ax, p, title, col, lw, aspect=asp, v_anchor=va)
            if c == 0:
                ax.set_ylabel(
                    rlbl, fontsize=6.0, fontweight="bold",
                    color=SAGE if r == 1 else INDIGO, labelpad=3.0,
                )

    pdf = OUT / "fig_sc_ucomp.pdf"
    png = OUT / "fig_sc_ucomp.png"
    fig.savefig(pdf, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(png, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Saved {pdf} and {png}")


if __name__ == "__main__":
    main()
