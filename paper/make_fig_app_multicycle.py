"""
Appendix Figure: Multi-Cycle Temporal Extrapolation Across >2x the 68-Frame Beat Period (T=137f)
Reads directly from verified results/rebuttal_w1_w5.json (Scheme D palette, zero hardcoded drift).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

TOPCONF_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
}
mpl.rcParams.update(TOPCONF_RCPARAMS)

DATA_P = Path("/Users/hezihao/Documents/New project/unilatent/results/rebuttal_w1_w5.json")
OUT_DIR = Path("/Users/hezihao/Documents/New project/unilatent/paper/figures")
d = json.loads(DATA_P.read_text())["w5a_multicycle"]["routes"]

INDIGO = "#364980"
SAGE = "#3D7A68"
BRICK = "#A84A3E"
SLATE = "#475569"
GOLD = "#9A6B2F"
INK = "#1A202C"

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(6.75, 2.38), facecolor="#FFFFFF",
    gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.25, "left": 0.075, "right": 0.985, "top": 0.74, "bottom": 0.19},
)

# Panel (a): Per-frame PSNR(t) across t=0..136 (>2 full 68-frame lcm(17,4) cycles!)
t = np.arange(137)
curves = [
    ("minimax_h3->wan21", "H3→W2.1 (17f→4f, 1-hop)", INDIGO, "-", 1.45),
    ("minimax_h3->hunyuan", "H3→HY (unseen 2-hop)", SAGE, "-", 1.25),
    ("minimax_h3->wan22", "H3→W2.2 (2-hop)", "#6C7DA8", "--", 1.15),
    ("ltx23->wan21", "LTX-2.3→W2.1 (8f→4f)", GOLD, "-.", 1.15),
    ("wan21->minimax_h3", "W2.1→H3 (4f→17f)", BRICK, ":", 1.25),
]

ax1.axvspan(65, 71, color="#EAEFF8", alpha=0.85, zorder=0)
ax1.axvline(68, color=INDIGO, linestyle="--", linewidth=0.85, alpha=0.75, zorder=1)
ax1.axvline(136, color=INDIGO, linestyle="--", linewidth=0.85, alpha=0.75, zorder=1)
ax1.axvline(32, color="#94A3B8", linestyle=":", linewidth=0.75, alpha=0.8, zorder=1)

for rk, lbl, col, ls, lw in curves:
    y = np.array(d[rk]["T137"]["per_frame_psnr_gt"], dtype=float)
    ax1.plot(t, y, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=3)

ax1.text(32, 28.55, "Train 33f", ha="center", va="bottom", fontsize=6.0, color="#64748B")
ax1.text(68, 28.55, "1× Beat (t=68)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=INDIGO)
ax1.text(133.0, 28.55, "2× (t=136)", ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=INDIGO)

ax1.set_xlim(0, 136)
ax1.set_ylim(18.8, 29.4)
ax1.set_xticks([0, 32, 68, 102, 136])
ax1.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.25, color="#94A3B8")
ax1.set_xlabel("Frame Index t (T = 137f, 6 Curated 180f Clips @ 256²)", fontsize=7.2, color=INK)
ax1.set_ylabel("Per-Frame GT PSNR (dB ↑)", fontsize=7.2, color=INK)
ax1.set_title("(a) Per-Frame Fidelity Across 2.01× Beat Cycle", fontsize=7.8, fontweight="bold", color=INK, loc="left", pad=27.0)
ax1.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=3, handlelength=1.35, columnspacing=0.60, handletextpad=0.28, fontsize=5.8)

# Panel (b): Cycle 1 (f0..67) vs Beat-1 Seam (f65..71) vs Cycle 2 (f68..135) grouped stability
r_short = ["H3→W2.1", "H3→HY*", "H3→W2.2†", "LTX→W2.1", "W2.1→H3"]
r_keys = ["minimax_h3->wan21", "minimax_h3->hunyuan", "minimax_h3->wan22", "ltx23->wan21", "wan21->minimax_h3"]
c1 = [d[k]["T137"]["slices_gt"]["cycle1_f0_67"] for k in r_keys]
sm = [d[k]["T137"]["slices_gt"]["beat1_seam_f65_71"] for k in r_keys]
c2 = [d[k]["T137"]["slices_gt"]["cycle2_f68_135"] for k in r_keys]

x = np.arange(len(r_short))
w = 0.25
ax2.bar(x - w, c1, width=w, color=INDIGO, alpha=0.92, label="Cycle 1 (f0–67)")
ax2.bar(x, sm, width=w, color=SAGE, alpha=0.92, label="Seam (f65–71)")
ax2.bar(x + w, c2, width=w, color="#8DA0C4", alpha=0.92, label="Cycle 2 (f68–135)")

for xi, v1, vs, v2 in zip(x, c1, sm, c2):
    delta = v2 - v1
    ax2.text(xi, max(v1, vs, v2) + 0.30, f"{delta:+.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=SAGE if abs(delta) <= 0.25 else SLATE)

ax2.set_xticks(x)
ax2.set_xticklabels(r_short, rotation=18, ha="right", fontsize=6.4, color=INK)
ax2.set_ylim(18.5, 28.5)
ax2.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.25, color="#94A3B8")
ax2.set_axisbelow(True)
ax2.set_ylabel("Slice GT PSNR (dB ↑)", fontsize=7.2, color=INK)
ax2.set_title("(b) Cycle 1 vs. Seam vs. Cycle 2 Stability", fontsize=7.8, fontweight="bold", color=INK, loc="left", pad=27.0)
ax2.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.04), ncol=3, handlelength=1.0, columnspacing=0.45, handletextpad=0.25, fontsize=5.7)

pdf_p = OUT_DIR / "fig_app_multicycle.pdf"
png_p = OUT_DIR / "fig_app_multicycle.png"
fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.015)
fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.015)
plt.close(fig)
print(f"Saved {pdf_p} and {png_p}")
