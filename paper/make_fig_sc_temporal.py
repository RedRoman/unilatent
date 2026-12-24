#!/usr/bin/env python3
"""
Main-Body Single-Column Figure: Multi-Frame 480p Temporal Consistency (t = 0, 16, 32 + Oracle)
(3.25 x 2.40 in, exact 1:1 ICML single-column width, Scheme D, 300 DPI).

4 dynamic 480p scenes x 4 columns = 16 tiles (ZERO overlap with other main-body figures):
  - Playful Puppy:   Unseen H3 -> HY* (33.3 dB)
  - Track Athletes:  Unseen H3 -> W2.2* (30.6 dB)
  - Harbor Boats:    W2.1 -> LTX-2.3 (31.8 dB)
  - Ocean Waves:     Cog -> W2.1 (27.3 dB)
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
T3D = HERE / "gallery_v85_staging/temporal_3d"
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INDIGO = "#364980"
SAGE = "#3D7A68"
INK = "#1A202C"
MUTED = "#5E6878"
RULE = "#D6DCE5"

ROWS = [
    ("v09_playful_puppy", "minimax_h3", "hunyuan", "H3→HY*\n33.3 dB", SAGE),
    ("v08_track_athletes", "minimax_h3", "wan22", "H3→W2.2†\n30.6 dB", SAGE),
    ("v13_harbor_boats", "wan21", "ltx23", "W2.1→LTX\n31.8 dB", INDIGO),
    ("v11_ocean_waves", "cogvideox", "wan21", "Cog→W2.1\n27.3 dB", INDIGO),
]


def draw(ax, path: Path, color: str, lw: float) -> None:
    im = Image.open(path).convert("RGB")
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(color if lw > 0.9 else RULE)
        sp.set_linewidth(lw)


def main() -> None:
    fig = plt.figure(figsize=(3.25, 1.92), facecolor="#FFFFFF")
    gs = GridSpec(
        4, 4, figure=fig,
        wspace=0.040, hspace=0.065,
        left=0.140, right=0.996, top=0.910, bottom=0.010,
    )
    cols = ["t = 0", "t = 16", "t = 32", "Oracle (16)"]
    frames = [0, 16, 32]
    for r, (cname, src, tgt, rlbl, rcol) in enumerate(ROWS):
        for c in range(4):
            ax = fig.add_subplot(gs[r, c])
            if c < 3:
                p = T3D / f"{cname}_{src}_to_{tgt}_f{frames[c]:02d}.png"
                draw(ax, p, rcol, 1.05)
            else:
                p = T3D / f"{cname}_{tgt}_ora_f16.png"
                draw(ax, p, MUTED, 0.65)
            if r == 0:
                ax.set_title(
                    cols[c], fontsize=6.4,
                    fontweight="bold" if c < 3 else "normal",
                    color=INK if c < 3 else MUTED,
                    pad=3.0,
                )
            if c == 0:
                ax.set_ylabel(
                    rlbl, fontsize=6.0, fontweight="bold",
                    color=rcol, labelpad=3.5,
                )

    pdf = OUT / "fig_sc_temporal.pdf"
    png = OUT / "fig_sc_temporal.png"
    fig.savefig(pdf, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(png, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"Saved {pdf} and {png}")


if __name__ == "__main__":
    main()
