# Diagram Brief: Figure 2 — UniLatent Architecture & Zero-Pair Onboarding (`fig_method`)

## 1. One-Sentence Takeaway & Venue Target
- **Takeaway**: `UniLatent` routes any source VAE $i$ to any target VAE $j$ through one frozen 53.98M spatiotemporal foundation backbone $\mathcal{B}_\Theta = (f_{\text{enc}}, f_{\text{dec}})$ in a normalized canonical anchor space $\mathcal{U}$, onboarding unseen VAEs with zero cross-VAE pairs via analytic $R=4$ phase-aligned basis cores, symmetric mid-hierarchy trunk grafting, and `0.0 ms` mergeable high-rank DW-LoRA.
- **Target Venue & Printed Width**: ICML 2027 two-column `figure*`, printed width **`6.75 in`** (`486 pt`).
- **Logical Canvas & Printed Typography Scale**: **`920 x 476 px`** (`aspect = 1.93:1`, prints at `6.75 x 3.49 in`, scale = **`0.528 pt/px`**).
  - Stage headers (`1.`, `2.`, `3.`, `4.`): `15.5–16 px` (`8.2–8.5 pt` printed) bold `#1A202C`
  - Module headings: `13–14 px` (`6.9–7.4 pt` printed) bold `#1A202C`
  - Secondary annotations / math labels: `11.5–12.5 px` (`6.1–6.6 pt` printed — strictly `>= 6.0 pt` hard floor!)
  - Subscripts / superscripts / micro-ticks: `9.5–10 px` (`5.0–5.3 pt` printed — strictly `>= 4.8 pt`!)

## 2. Unified Palette Contract — Scheme D (`Deep Academic Indigo & Muted Sage`)
- **85%–90% Neutral Skeleton**: Canvas `#FFFFFF`, neutral stage backdrop `#F6F7FA`, hairline border `#D6DCE5` (`1.0 px`), solid inference arrows & primary ink `#1A202C` (`1.4 px`), muted ink `#5E6878`.
- **Hero Accent (Core Contribution)**: Deep Academic Indigo **`#364980`** (border `1.5 px`, highlight fill `#EAEFF8`, mid `#6C7DA8`) — used on Stage 2 Frozen Foundation Backbone + Mergeable DW-LoRA.
- **Secondary Positive Accent**: Cool Muted Sage **`#3D7A68`** (border `1.3 px`, subtle tint `#E7F2EE`) — used on Stage 3 Canonical Space $\mathcal{U}$ & Native Compositing.
- **Training-Only Supervision Accent**: Muted Brick **`#A84A3E`** (dashed arrows `4.5,3.2`, hairline dashed cards with `#FFFFFF` or ultra-subtle `#FAF5F4` fill — NEVER paint full columns baby-pink or butter-yellow!).

## 3. Exact Faithfulness to Code (`src/unilatent/model_fm.py` & `scripts/train_fm_gate.py`)
1. **Inference Forward Path (Solid `#1A202C` Arrows ONLY)**:
   - Input heterogeneous latent $z_A$ (2D image or 3D video; e.g. $4$–$128$ ch, $8\times$/$16\times$/$32\times$ spatial, $4\text{f}$/$8\text{f}$/$17\text{f}$ temporal).
   - **Stage 1 (`Per-VAE Interface f_i`)**:
     - Computes dual streams: (i) **Analytic $R=4$ Continuous-Phase $3\times 3$ Basis Core** + **Center-Aligned Temporal Aligner** ($K_t=5$) producing linear prior $u_{\text{lin}}$, and (ii) **Mid-Hierarchy Trunk Graft** (optional frozen source-VAE prefix features at $4\times$/$2\times$ or ViT-$K$ layers, skipped in Pure-IO mode) producing spatial/temporal feature $h_{\text{in}}$.
     - Concatenates $[h_{\text{in}}, u_{\text{lin}}]$ and feeds into `f_enc`.
   - **Stage 2 (`Frozen Foundation Backbone B_Θ + Folded LoRA`)**:
     - Shared frozen `53.98M` backbone halves (`f_enc` for Stage 1$\to$3; `f_dec` for Stage 3$\to$4).
     - Internal micro-mechanics of each `BackboneHalf`: `STBlock (2D+3D)` $\to$ `Shifted 2D-RoPE` ($8\times 8$) $\to$ `16× Sliding Temporal Attn` ($w_t=4$) $\to$ `Virtual-4× Sub-Pixel Branch` (downsample/fuse back to $8\times$).
     - Per-VAE high-rank DW-LoRA ($r=48/64$) folds algebraically into frozen base weights before deployment: $W_k = W_0 + \frac{\alpha}{r} B_k A_k$ (`0.0 ms` inference overhead!).
     - Residual projection `u_lin + Δu` outputs canonical latent $u \in \mathcal{U}$.
   - **Stage 3 (`Canonical Space U`)**:
     - Standardized anchor manifold $\mathcal{U} \in \mathbb{R}^{16 \times T_u \times H/8 \times W/8}$ (`Wan 2.1` $8\times, 4\text{f}$ lattice).
     - Supports BOTH: (i) **Zero-Shot 2-Hop Routing** $T_{i\to j} = g_j \circ f_i$, and (ii) **Native Cross-Model Compositing** $u_{\text{mix}} = M \odot u_A + (1-M) \odot u_B$ directly in $\mathcal{U}$ (zero pixel decode).
   - **Stage 4 (`Per-VAE Endpoint g_j`)**:
     - Runs `f_dec` with target $j$'s folded weights ($W_0 + B_j A_j$) on $u$, then target **Endpoint** (analytic $R=4$ basis + symmetric mid-hierarchy trunk graft into target VAE encoder tail) to synthesize $\hat{z}_B$ for frozen target decoders, 1K SR, editors, or 5B Video DiTs.
2. **Training-Only Supervision Zone (Dashed Brick `#A84A3E` Arrows ONLY — STRICTLY OFF THE SOLID INFERENCE PATH!)**:
   - **T1 (Zero-Pair Anchor Onboarding)**: Trains each new VAE $k$ strictly on $(z_k, u^*(x))$ with **0 cross-VAE pairs**; includes `Virtual-4× Aux-RGB` head (discarded at inference) and **Self-Cycle Latent Perturbation** ($u + \epsilon$) for 2-hop robustness.
   - **T2 (Stage-1 Spectral Pullback & Structure)**: Offline 2D/3D-FFT frequency-preconditioned pullback metric $\delta^\top \bar{G}_k \delta$, source-consistent 2D target ($0.8 z_{\text{rt}} + 0.2 z_{\text{in}}$), plus anti-grid & channel-balanced patch loss.
   - **T3 (Stage-2 Perceptual & Generator-Manifold Alignment)**: LPIPS/DISTS + Relativistic GAN (disabled on DiT-sensitive targets using $0.08\sigma$ DiT-norm loss) + genuine DiT `[Gen]` latents to close off-encoder-manifold shift.

## 4. Mandatory Full-Bleed Equal-Height Grid Contract (`x = 12..908`)
Top inline header line (`y = 6..24`): Left clean title `(a) Inference Pipeline (Solid) & Zero-Pair Onboarding Supervision (Dashed)` and right subtle inline legend (`─── Inference (0.0 ms LoRA)` in `#1A202C`, `- - - Training-only` in `#A84A3E`).

- **Row 1 — Main End-to-End Inference Pipeline (`y = 28..330`, `h = 302 px`, 4 equal-height columns with `12 px` gutters, ZERO floating boxes!)**:
  - **Col 1 (`x = 12..216`, `w = 204 px`)**: `1. Source Interface f_i` (neutral `#F6F7FA` card, `#D6DCE5` border)
    - Top: Source latent $z_A$ 3D lattice stack micro-schematic (1 of 3 micro-schematics).
    - Middle: Two aligned sub-cards: `R=4 Phase Basis (3×3)` + `Temporal Aligner (K_t=5)` yielding $u_{\text{lin}}$, and `Mid-Hierarchy Trunk Graft` (optional, Pure-IO skips) yielding $h_{\text{in}}$.
    - Bottom: Concat `[h_in, u_lin]` badge with crisp right arrow to Col 2.
  - **Col 2 (`x = 228..496`, `w = 268 px`)**: `2. Frozen Backbone B_Θ + Merged LoRA` (**Hero Indigo `#364980` `1.6 px` border, `#EAEFF8` fill**)
    - Top lock row: `Frozen 53.98M Base W_0` + folded formula chip: $W_k = W_0 + \frac{\alpha}{r} B_k A_k$ (`0.0 ms`).
    - Center micro-architecture stack (clean compact 4-block vertical flow inside `#FFFFFF` inner frame):
      `STBlock (2D+3D)` $\to$ `Shifted 2D-RoPE (8×8)` $\to$ `16× Sliding Temp. Attn` $\to$ `Virtual-4× Sub-Pixel` (with tiny dashed stub downward labeled `Aux-4× RGB` for training only!).
    - Bottom: Residual merge `u = u_lin + Δu` (for `f_enc`; shared dual half `f_dec` feeds Stage 4). Note clearly: `Shared f_enc (i→U) & f_dec (U→j)`.
  - **Col 3 (`x = 508..672`, `w = 164 px`)**: `3. Canonical Space U` (**Sage `#3D7A68` `1.4 px` border, `#E7F2EE` fill**)
    - Top: Standardized 3D tensor cube schematic $\mathcal{U}$ ($16\text{ch}, 8\times, 4\text{f}$).
    - Middle: Compact formula card: `Zero-Shot Routing` $T_{i\to j} = g_j \circ f_i$.
    - Bottom: **Native $\mathcal{U}$ Compositing** mini spatial-mask schematic (2-tile blend $M \odot u_A + (1\!-\!M) \odot u_B$, 2nd of 3 micro-schematics) with label `2D/3D Blending in U`.
  - **Col 4 (`x = 684..908`, `w = 224 px`)**: `4. Target Endpoint g_j` (neutral `#F6F7FA` card, `#D6DCE5` border)
    - Top: `f_dec` with target folded LoRA ($W_0 + B_j A_j$) on $u$.
    - Middle: `R=4 Phase Basis` + `Symmetric Trunk Graft` (into target VAE encoder tail, optional in Pure-IO).
    - Bottom: Target latent $\hat{z}_B$ 3D lattice stack (3rd of 3 micro-schematics) + compact 2-row sink pill: `Frozen Decoders · 1K SR · Editors · 5B DiT`.

- **Row 2 — Training-Only Supervision Strip (`y = 350..466`, `h = 116 px`, 3 equal-height columns with `12 px` gutters, dashed Brick `#A84A3E` border, `#FFFFFF` fill with `#FAF5F4` top tint strip)**:
  - **T1 (`x = 12..302`, `w = 290 px`)**: `T1. Zero-Pair Anchor Onboarding` — `Anchor Pairs Only (z_k, u*(x)) · 0 Cross-Pairs` | `Virtual-4× Aux-RGB` + `Latent Noise (u + ε)` (short dashed upward arrow at `x=260` to Col 2 `Aux-4×` / Col 3 `U`).
  - **T2 (`x = 314..604`, `w = 290 px`)**: `T2. Stage-1 Spectral Pullback` — Signature formula $\delta^\top \bar{G}_k \delta$ (offline 2D/3D-FFT Hessian) | `Source-Consistent 2D Target` + `Anti-Grid Patch Loss` (short dashed upward arrow at `x=560` to Col 3 `U` / Col 4 `g_j`).
  - **T3 (`x = 616..908`, `w = 292 px`)**: `T3. Stage-2 Perceptual & [Gen] Alignment` — `LPIPS + DISTS + Relativistic GAN` | `0.08σ DiT-Norm` + `Genuine DiT [Gen] Latents` (short dashed upward arrow at `x=796` to Col 4 `z_B`).

## 5. Explicit Cut List & Wire / Formula Budget Check
- **Long cross-module bypass wires**: `0` (all arrows are direct adjacent column links or short vertical dashed arrows across the `20 px` corridor between Row 1 and Row 2!).
- **Micro-schematics**: Exactly `3` (heterogeneous source/target 3D lattice cubes + canonical $\mathcal{U}$ spatial compositing mask — ZERO waveform/sparkline spam!).
- **Signature formulas**: Exactly `3` ($W_k = W_0 + \frac{\alpha}{r} B_k A_k$, $T_{i\to j} = g_j \circ f_i$, $\delta^\top \bar{G}_k \delta$).
- **Zero prose sentences**, **zero benchmark scores**, **zero internal dev/version tags** (`v8`/`v8.5`/`FM`/`v7`/`exp*`), **zero `LatentPrism` mentions**.
- **Single-Source Outputs**: `paper/diagram_method/build_method.py` generating `paper/diagram_method/fig_method.svg` and `paper/diagram_method/layout_spec.json` (rich native shapes/text/arrows for `render_and_audit_diagram.py`).
