# Diagram Brief — UniLatent Figure 2 (Method Overview, Xudong Li 2026 Editorial Serif Aesthetic)

## 1. Objective & Aesthetic Direction
Redraw Figure 2 (`fig_method`) of **UniLatent** (ICML 2027, `unilatent/paper/main.tex` R3) in the **Xudong Li 2026 Editorial Concrete-Artifact Serif Style** (`Q-DeepSight` / `OmniView-Space` / `PFD-IQA` Fig 2 polish), harmonized with our unified **Scheme D** academic palette:
- **Typography**: `Georgia, "Times New Roman", Times, serif` across ALL headings, module titles, labels, and mathematical notation (bold for headers, italic serif for variables, upright serif for operators/subscripts) so the figure integrates seamlessly into ICML Times/Computer Modern LaTeX prose—ZERO web-UI sans-serif feel!
- **ZERO broken raw Unicode math glyphs**: NEVER use `𝕀`, `ℒ`, `ℝ`, `𝔼`, `𝒫` (`U+1D400..U+1D7FF` or `U+2102..U+213F`). Render `L` as italic Georgia serif `<tspan font-style="italic">L</tspan>`, `U` as `<tspan font-style="italic" font-weight="700">U</tspan>`, `B` as `<tspan font-style="italic" font-weight="700">B</tspan>` with Greek subscript `Θ`.
- **Crisp Borders & Palette (85%–90% Neutral-First Scheme D)**:
  - Canvas `#FFFFFF`; outer main panel `#F8F9FB` with sharp `0.95 px` charcoal-slate solid border `#334155` (`rx=6`).
  - Solid inference arrows: crisp pure charcoal `#1A202C` (`1.35 px`), compact sharp arrowheads.
  - Optional symmetric graft arrows/frames: muted indigo-slate `#5A6D94` (`stroke-dasharray="4 2.8"`, `1.2 px`).
  - Training-only supervision arrows/frame: muted brick `#A84A3E` (`stroke-dasharray="4.5 3"`, `1.2 px`).
  - Hero accent (Substrate / LoRA): Deep Academic Indigo `#364980` (light tint `#EAEFF8`, soft mid `#6C7DA8`).
  - Canonical Space `U` accent: Cool Muted Sage `#3D7A68` (light tint `#EBF4F0`).
  - Training-only accent: Muted Brick `#A84A3E` (light tint `#F6EAE8`).
  - Clean flat vector micro-icons ONLY: tiny crisp geometric snowflake (`#364980`) = Frozen Weights; tiny crisp geometric flame (`#B8532F`) = Tunable Adapter; crisp circle `⊕` = Residual / Mask Blend. **ZERO system emojis or cartoonish clip-art.**
- **NO giant slide-style top title banner** (LaTeX caption holds the title).

## 2. Canvas, Printed Typography & Full-Bleed Margins
- **Logical ViewBox**: `960 x 470` (`2.04:1`, prints at `6.75 x 3.30 in`, scale `0.50625 pt/px`).
- **Outer Visual Bounds**: Flush full-bleed `x = 4..956` (`<= 0.6%` left/right outer margin, combined `L+R <= 1.5%`), `y = 4..466`.
- **Printed Font Floor**:
  - Card headers / section tabs: `14–15 px` (`7.1–7.6 pt`) bold serif.
  - Primary module labels / equations: `12.5–13.5 px` (`6.3–6.8 pt`) serif.
  - Secondary annotations / legend items: `12.0 px` (`6.08 pt` — NEVER below `11.8 px` except 1–2 char subscripts at `>= 9.5 px` / `4.8 pt`!).
- **Word Budget**: `85–115` total words (strictly `<= 128` words), zero prose sentences, zero internal version/run IDs.

## 3. Embedded Real Visual Assets (Staged Under `./assets/`, Embed as Base64 Data URIs in SVG)
1. `./assets/src3d_beach.png` — Bright sunny Mediterranean beach 3D video clip frame (`560x323`).
2. `./assets/src2d_balloons.png` — Golden sunrise Cappadocia hot-air balloons 2D still (`560x323`).
3. `./assets/ours_u_comp.png` — Genuine UniLatent single-pass native `U`-composited blend of the 2D balloons + 3D beach (`560x323`).

## 4. Exact 3-Row Editorial Coordinate Grid (Zero Floating Boxes, Zero Dead Voids)

### Row 1 — Top Band (`x = 4..956, y = 4..216`, height `212 px`): Global Inference & Zero-Shot Routing Pipeline
Framed in crisp `#F8F9FB` (`stroke="#334155"`, `rx=6`), subtle top-left corner pill tag `Global Inference Pipeline` (`#334155` text on `#EDF1F7`, `12.5 px` bold serif) and clean left-to-right data flow across 5 balanced columns:
1. **Col 1 — Heterogeneous 2D/3D Inputs & Frozen Source VAE `E_i` (`x = 14..152`)**:
   - Top thumbnail: **3D Video Clip** rendered as a crisp staggered 3-frame mini-stack using `src3d_beach.png` (`86x48 px`), with tiny crisp label `3D Clip` + frozen `E_i` badge (with snowflake vector icon).
   - Bottom thumbnail: **2D Still (`T=1`)** using `src2d_balloons.png` (`86x48 px`), labeled `2D Still (T=1)`.
   - Clean converging arrows into a compact crisp isometric **Source Latent Cube `z_i`** (`x=112..148`, blue-indigo 3D tensor cube).
   - Dashed slate downward-right arrow labeled `Trunk h_in` (optional truncated source decoder trunk) running cleanly along the bottom rail (`y=198`) into `Source Interface I_i`.
2. **Col 2 — Source Interface `I_i` + Frozen Encoder `f_enc` (`x = 166..400`)**:
   - **`Source Interface I_i`** (`x = 166..256, y = 34..182`, crisp white box, `#364980` `1.0 px` border, flame icon top-right):
     - Inside: mini 2-row schematic showing `Phase Cores` (tiny clean phase grid) outputting `u_lin`, plus dashed `h_in` concat merge at bottom.
   - Clean solid arrow `u_lin` splitting cleanly: main branch enters **`Frozen f_enc`** (`x = 274..372, y = 38..154`, `#EAEFF8` fill, `#364980` `1.3 px` hero border, snowflake `W_0` + flame `ΔW_i` dual badges, compact 3-bar multi-scale motif inside showing `4×/8×/16×`), while a clean orthogonal lower skip arc (`y = 178`) carries `u_lin` directly to residual `⊕` (`cx = 388, cy = 96`) where `Δu` adds to `u_lin` producing `u`!
   - Clean thin downward dashed pointer tick at `x = 211` (linking `I_i` to Bottom Card `(a)`) and `x = 323` (linking `f_enc` to Bottom Card `(b)`).
3. **Col 3 — Canonical Space `U` Hub (`x = 414..568, y = 26..204`)** — Visual Centerpiece:
   - Crisp Sage zone (`#EBF4F0` fill, `#3D7A68` `1.2 px` border, `rx=5`), bold serif header `Canonical Space U` + tiny subtitle `Wan 2.1 · 8×, 4f`.
   - Upper motif: 3 clean stacked translucent sage isometric lattice planes + signature routing formula `T_{i→j} = g_j(f_i(z_i))` (italic Georgia serif).
   - Lower motif (**Real Visual Proof of Native `U`-Compositing**): crisp real image thumbnail `ours_u_comp.png` (`116x56 px`, with subtle diagonal mask split line & tiny `M` badge) + compact label `Native U-Blend: M⊙u_A + (1−M)⊙u_B`.
4. **Col 4 — Frozen Decoder `f_dec` + Target Interface `O_j` (`x = 582..798`)**:
   - Solid arrow from `U` into **`Frozen f_dec`** (`x = 584..682, y = 38..154`, `#EAEFF8` fill, `#364980` `1.3 px` hero border, snowflake `W_0` + flame `ΔW_j` dual badges, symmetric 3-bar multi-scale motif).
   - Solid arrow into **`Target Interface O_j`** (`x = 698..792, y = 34..182`, crisp white box, `#364980` `1.0 px` border, flame icon top-right): shows `Phase Aligner` + optional dashed `Symmetric Graft` arrow along bottom rail (`y=198`) to frozen target encoder tail `E_j^tail`.
5. **Col 5 — Target Latent `ẑ_j` & Frozen Downstream Ecosystem (`x = 812..948`)**:
   - Crisp isometric **Target Latent Cube `ẑ_j`** (`x=814..850, y=54..96`) receiving solid arrow from `O_j`.
   - Solid arrow right/down into a crisp **Real Decoded / Pixel-Free Output Thumbnail** (`ours_u_comp.png` / `src3d_beach.png` clean framed preview `86x48 px` with tiny snowflake `D_j` badge), above 3 stacked crisp compact frozen downstream chips (`23 MB FlashDecoder`, `1K Video SR`, `SDXL Edit / 5B DiT`, `#FFFFFF` fill, `#CBD5E1` `0.9 px` border).

### Row 2 — Bottom Zoomed Mechanism Band (`y = 228..434`, height `206 px`): Three Equal-Height Breakdowns
Strictly aligned `y_top = 228`, `y_bottom = 434`, gutters `10 px` (`x = 4..314`, `324..636`, `646..956`):
- **Card (a) `x = 4..314`: `(a) Phase Alignment & Symmetric Grafting`**
  - Header tab (`y=228..254`, `#EAEFF8` fill, `#364980` bold serif text, `#364980` `1.0 px` outer card border, `#FFFFFF` body).
  - **Upper sub-zone (`y=260..344`) — Analytic `R=4` Phase Cores**: Clean coprime temporal lattice (`17f` top source nodes → `4f` bottom target slots, shaded `K_t=5` receptive cones, crisp label `17f ↔ 4f Beat · R=4 Ridge → u_lin`).
  - **Lower sub-zone (`y=350..426`) — Pure-IO vs. Symmetric Trunk Graft**: Clean hairline divider; shows `Pure-IO` direct arrow alongside dashed `Sym. Graft` stepped 3-block encoder/decoder trunk (`4×/2× CNN` or `ViT L18`) bridging `32× ↔ 8×` without pixel decode.
- **Card (b) `x = 324..636`: `(b) Frozen Substrate B_Θ & Folded LoRA`** (Hero Focal Card!)
  - Header tab (`y=228..254`, solid Deep Indigo `#364980` fill, pure white bold serif text, `#364980` `1.3 px` outer hero border, `#FFFFFF` body).
  - **Upper sub-zone (`y=260..336`) — Mergeable High-Rank LoRA (`0.0 ms`)**: Clean visual matrix folding: `5×5` light-indigo matrix `W_0` (with tiny snowflake badge) `+` tall `5×2` dark-indigo matrix `B_k` `×` wide `2×5` matrix `A_k` (with tiny flame badge) `=` merged `5×5` dense matrix `W_k`, with crisp serif equation `W_k = W_0 + (α/r) B_k A_k` underneath.
  - **Lower sub-zone (`y=342..426`) — 3-Tier Spatiotemporal Substrate**: Crisp 3-tier nested stack:
    - Top bar: `4× Sub-Pixel` (light indigo, with short brick dashed training-only `Aux-RGB` tap to the right);
    - Middle bar: `8× STBlock + 2D-RoPE` (solid `#364980` bar, white bold serif text);
    - Bottom bar: `16× BlurPool + Temp. Attn` (soft indigo tint);
    - Clean bottom residual arc `u_lin` bypassing into `⊕` -> `u`.
- **Card (c) `x = 646..956`: `(c) Anchor-Only O(N) Two-Stage Training`** (Training-Only!)
  - Header tab (`y=228..254`, `#F6EAE8` fill, `#A84A3E` bold serif text, `#A84A3E` `1.05 px` dashed outer card border `stroke-dasharray="4.5 3"`, `#FFFFFF` body).
  - **Top strip (`y=260..298`) — Single-VAE Anchor Tuples**: Clean visual node pair `z_k` ↔ `u*(x)` (`O(N)` anchor-only, zero `(z_i, z_j)` pairs) + tiny circular self-cycle arrow `u + ε` (`Self-Cycle`).
  - **Bottom-left (`x=656..802, y=306..424`) — Stage 1: Spectral Pullback**: Crisp `5×5` anisotropic 2D/3D-FFT frequency-gain heatmap tile (`Ḡ_k(ω)` in restrained indigo-neutral-brick ramp) + crisp formula `L_S1 = δ^T Ḡ_k δ + L_grad + L_aux4x`.
  - **Bottom-right (`x=810..946, y=306..424`) — Stage 2: Perceptual & [Gen]**: Crisp dual-distribution overlap curve (`[Enc]` indigo curve + `[Gen]` brick curve converging) + compact labels `LPIPS · DISTS`, `DiT-Norm Guard`, `28-step [Gen] Mix`.

### Row 3 — Unified Single-Row Bottom Legend Strip (`x = 4..956, y = 442..466`, height `24 px`)
Crisp `#F8F9FB` strip (`stroke="#CBD5E1"`, `0.8 px`, `rx=4`) containing 6 evenly spaced legend keys at `12.0 px` (`6.08 pt`) serif:
1. Solid charcoal arrow `Inference Flow`
2. Dashed slate arrow `Optional Graft`
3. Dashed brick arrow `Training-Only`
4. Geometric snowflake vector `Frozen (W_0, E_k, D_k)`
5. Geometric flame vector `Tunable (I_k, O_k, ΔΘ_k)`
6. Circle `⊕` `Residual / Blend`

## 5. Single-Source Deliverables Required from `build_fig_method_editorial.py`
- `fig_method_editorial.svg` (pure vector SVG with embedded base64 thumbnails from `./assets/`)
- `layout_spec.json` (complete native editable vector PPTX spec with >= 40 shapes/connectors/text boxes, Georgia serif font, matching exact coordinates and colors)
- Must run cleanly via `python3 build_fig_method_editorial.py` inside the target directory with zero external non-stdlib dependencies (or PIL if reading dimensions).
