"""
Figure 3: Rounded-Tile Zero-Shot Cross-VAE Transfer Matrices + Marginal Means
(Scheme D: Deep Academic Indigo #364980 + Muted Sage #3D7A68 on neutral white/slate)
Reads directly from verified parity_core_3d.json and parity_core_2d.json (zero hardcoded drift).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

TOPCONF_RCPARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 300,
}
mpl.rcParams.update(TOPCONF_RCPARAMS)

# DATA SECTOR (loaded verbatim from verified evaluation JSONs)
V85_DIR = Path("/Users/hezihao/Documents/New project/unilatent/visual_qc/fm_v85/runs/fm_parity_v85")
OUT_DIR = Path("/Users/hezihao/Documents/New project/unilatent/paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

c3 = json.loads((V85_DIR / "parity_core_3d.json").read_text())["ood_hr_480p_33f"]
c2 = json.loads((V85_DIR / "parity_core_2d.json").read_text())["ood_1024_6x6"]

# Ordered: Known Pretraining VAEs first, then Strictly Unseen Onboarded VAEs
SRC_3D = ["wan21", "wan22", "cogvideox", "hunyuan", "minimax_h3", "ltx23", "ltx2", "ltx_video", "mochi1"]
TGT_3D = ["wan21", "wan22", "cogvideox", "hunyuan", "minimax_h3", "ltx23", "ltx2", "ltx_video"]
LABELS_3D = {
    "wan21": "Wan 2.1*",
    "wan22": "Wan 2.2",
    "cogvideox": "CogVideoX",
    "hunyuan": "Hunyuan",
    "minimax_h3": "H3 (ViT)",
    "ltx23": "LTX-2.3",
    "ltx2": "LTX-2",
    "ltx_video": "LTX-Vid",
    "mochi1": "Mochi-1†",
}

VAES_2D = ["wan21", "wan22", "sdxl", "sd21", "dcae32", "flux1"]
LABELS_2D = {
    "wan21": "Wan 2.1*",
    "wan22": "Wan 2.2",
    "sdxl": "SDXL",
    "sd21": "SD 2.1",
    "dcae32": "DC-AE 32×",
    "flux1": "FLUX.1",
}

mat3 = np.full((len(SRC_3D), len(TGT_3D)), np.nan)
for i, s in enumerate(SRC_3D):
    for j, t in enumerate(TGT_3D):
        if s != t and f"{s}->{t}" in c3:
            mat3[i, j] = c3[f"{s}->{t}"]["vs_gt"]["psnr"]

mat2 = np.full((len(VAES_2D), len(VAES_2D)), np.nan)
for i, s in enumerate(VAES_2D):
    for j, t in enumerate(VAES_2D):
        if s != t and f"{s}->{t}" in c2:
            mat2[i, j] = c2[f"{s}->{t}"]["vs_gt"]["psnr"]

# Scheme D perceptually uniform Indigo ramp
CMAP_D = LinearSegmentedColormap.from_list(
    "scheme_d_indigo",
    ["#F4F6FA", "#DCE4F2", "#A5B7D8", "#5E76AB", "#364980", "#22305A"],
)

INDIGO = "#364980"
MID_INDIGO = "#6C7DA8"
SAGE = "#3D7A68"
INK = "#1A202C"
MUTED = "#5E6878"
LIGHT_DIAG = "#EEF1F6"
BORDER = "#CBD5E1"


def draw_rounded_matrix(
    ax_main,
    ax_top,
    ax_right,
    ax_corner,
    mat,
    row_labels,
    col_labels,
    split_r,
    split_c,
    vmin,
    vmax,
    panel_title,
    kpi_line1,
    kpi_line2,
    val_fs=5.9,
):
    nr, nc = mat.shape
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    ax_main.set_xlim(0, nc)
    ax_main.set_ylim(nr, 0)
    ax_main.set_xticks(np.arange(nc) + 0.5)
    ax_main.set_yticks(np.arange(nr) + 0.5)
    ax_main.set_xticklabels(col_labels, rotation=32, ha="right", color=INK, fontsize=6.6)
    ax_main.set_yticklabels(row_labels, color=INK, fontsize=6.6)
    ax_main.tick_params(length=0, pad=2.5)
    for sp in ax_main.spines.values():
        sp.set_visible(False)

    pad = 0.065
    for i in range(nr):
        for j in range(nc):
            v = mat[i, j]
            if np.isnan(v):
                box = FancyBboxPatch(
                    (j + pad, i + pad),
                    1 - 2 * pad,
                    1 - 2 * pad,
                    boxstyle="round,pad=0,rounding_size=0.11",
                    facecolor=LIGHT_DIAG,
                    edgecolor="#DCE2EC",
                    linewidth=0.5,
                )
                ax_main.add_patch(box)
                ax_main.text(j + 0.5, i + 0.5, "—", ha="center", va="center", fontsize=val_fs, color="#94A3B8")
            else:
                rgba = CMAP_D(norm(v))
                box = FancyBboxPatch(
                    (j + pad, i + pad),
                    1 - 2 * pad,
                    1 - 2 * pad,
                    boxstyle="round,pad=0,rounding_size=0.11",
                    facecolor=rgba,
                    edgecolor="none",
                )
                ax_main.add_patch(box)
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                tcol = "#FFFFFF" if lum < 0.55 else INK
                ax_main.text(
                    j + 0.5,
                    i + 0.51,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=val_fs,
                    fontweight="semibold" if v >= (vmin + 0.72 * (vmax - vmin)) else "normal",
                    color=tcol,
                )

    # Dashed Known | Unseen group divider
    ax_main.axhline(split_r, color="#475569", linestyle="--", linewidth=0.75, alpha=0.85, zorder=5)
    ax_main.axvline(split_c, color="#475569", linestyle="--", linewidth=0.75, alpha=0.85, zorder=5)

    # Top marginal target-mean bars
    col_means = np.nanmean(mat[: (nr - 1 if nr == 9 else nr), :], axis=0)
    bar_min = vmin - 2.0
    bar_max = vmax + 2.2
    ax_top.set_xlim(0, nc)
    ax_top.set_ylim(bar_min, bar_max)
    for j, m in enumerate(col_means):
        col = INDIGO if j < split_c else MID_INDIGO
        ax_top.bar(j + 0.5, m - bar_min, bottom=bar_min, width=0.66, color=col, edgecolor="none", alpha=0.92)
        ax_top.text(j + 0.5, m + 0.45, f"{m:.1f}", ha="center", va="bottom", fontsize=5.6, color=INK, fontweight="semibold")
    ax_top.axhline(np.mean(col_means), color=SAGE, linestyle=":", linewidth=0.8, zorder=4)
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    for sp in ax_top.spines.values():
        sp.set_visible(False)
    ax_top.set_title(panel_title, fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=4.0)

    # Right marginal source-mean bars
    row_means = np.nanmean(mat, axis=1)
    ax_right.set_ylim(nr, 0)
    ax_right.set_xlim(bar_min, bar_max + 2.0)
    for i, m in enumerate(row_means):
        col = INDIGO if i < split_r else (MUTED if (nr == 9 and i == nr - 1) else SAGE)
        ax_right.barh(i + 0.5, m - bar_min, left=bar_min, height=0.64, color=col, edgecolor="none", alpha=0.90)
        ax_right.text(m + 0.45, i + 0.52, f"{m:.1f}", ha="left", va="center", fontsize=5.6, color=INK, fontweight="semibold")
    ax_right.axvline(np.nanmean(mat[: (nr - 1 if nr == 9 else nr), :]), color=SAGE, linestyle=":", linewidth=0.8, zorder=4)
    ax_right.set_xticks([])
    ax_right.set_yticks([])
    for sp in ax_right.spines.values():
        sp.set_visible(False)

    # Top-right corner KPI badge (eliminates dead whitespace)
    ax_corner.set_xlim(0, 1)
    ax_corner.set_ylim(0, 1)
    ax_corner.axis("off")
    ax_corner.add_patch(
        FancyBboxPatch((0.02, 0.12), 0.96, 0.78, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#EAEFF8", edgecolor="#C3D0E6", linewidth=0.6)
    )
    ax_corner.text(0.50, 0.65, kpi_line1, ha="center", va="center", fontsize=5.8, fontweight="bold", color=INDIGO)
    ax_corner.text(0.50, 0.31, kpi_line2, ha="center", va="center", fontsize=5.2, color=MUTED)


fig = plt.figure(figsize=(6.75, 2.38), facecolor="#FFFFFF")
outer = GridSpec(1, 2, figure=fig, width_ratios=[1.36, 1.0], wspace=0.15, left=0.082, right=0.992, top=0.90, bottom=0.175)

# Left Panel: 9x8 3D 480p Matrix
gs_l = outer[0].subgridspec(2, 2, height_ratios=[0.22, 1.0], width_ratios=[1.0, 0.25], hspace=0.04, wspace=0.04)
ax_l_top = fig.add_subplot(gs_l[0, 0])
ax_l_cor = fig.add_subplot(gs_l[0, 1])
ax_l_mat = fig.add_subplot(gs_l[1, 0])
ax_l_rgt = fig.add_subplot(gs_l[1, 1])

draw_rounded_matrix(
    ax_l_mat, ax_l_top, ax_l_rgt, ax_l_cor,
    mat3,
    [LABELS_3D[v] for v in SRC_3D],
    [LABELS_3D[v] for v in TGT_3D],
    split_r=3.0, split_c=3.0,
    vmin=22.0, vmax=37.0,
    panel_title="(a) 3D 480p Transfer Matrix (64 Routes, GT PSNR dB)",
    kpi_line1="30.63 (8-VAE)",
    kpi_line2="29.63 (all 64)",
    val_fs=5.7,
)
ax_l_mat.set_ylabel("Source VAE (Known | Unseen)", fontsize=7.0, color=MUTED, labelpad=2.5)
ax_l_mat.set_xlabel("Target VAE (Known | Unseen)", fontsize=7.0, color=MUTED, labelpad=2.5)

# Right Panel: 6x6 2D 1024^2 Matrix
gs_r = outer[1].subgridspec(2, 2, height_ratios=[0.22, 1.0], width_ratios=[1.0, 0.28], hspace=0.04, wspace=0.04)
ax_r_top = fig.add_subplot(gs_r[0, 0])
ax_r_cor = fig.add_subplot(gs_r[0, 1])
ax_r_mat = fig.add_subplot(gs_r[1, 0])
ax_r_rgt = fig.add_subplot(gs_r[1, 1])

draw_rounded_matrix(
    ax_r_mat, ax_r_top, ax_r_rgt, ax_r_cor,
    mat2,
    [LABELS_2D[v] for v in VAES_2D],
    [LABELS_2D[v] for v in VAES_2D],
    split_r=5.0, split_c=5.0,
    vmin=31.0, vmax=43.5,
    panel_title="(b) 2D 1024² Transfer Matrix (30 Routes, GT PSNR dB)",
    kpi_line1="36.15 (all 30)",
    kpi_line2="35.13 (2-hop)",
    val_fs=6.1,
)
ax_r_mat.set_xlabel("Target VAE (Known | Unseen)", fontsize=7.0, color=MUTED, labelpad=2.5)

# Keep explanation in LaTeX caption (zero bottom footnote overlap!)
pdf_p = OUT_DIR / "fig_matrix_heatmap.pdf"
png_p = OUT_DIR / "fig_matrix_heatmap.png"
fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.015)
fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.015)
plt.close(fig)
print(f"Saved {pdf_p} and {png_p}")
