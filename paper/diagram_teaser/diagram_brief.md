# Diagram Brief: Figure 1 — Page-1 Teaser (`fig_teaser`)

## 1. One-Sentence Takeaway & Venue Target
- **Takeaway**: One frozen 53.98M latent foundation backbone (`UniLatent`) replaces $O(N^2)$ pairwise bridges with $O(N)$ zero-pair plug-in onboarding across 13 heterogeneous 2D/3D VAEs (156 zero-shot routes, `0.0 ms` merged LoRA), delivering high-fidelity visual transfer across $1024^2$ 2D, asymmetric 480p 3D, unseen-to-unseen video, and genuine 28-step DiT generation super-resolution.
- **Target Venue & Printed Width**: ICML 2027 two-column `figure*` Page-1 Teaser, printed width **`6.75 in`** (`486 pt`).
- **Logical Canvas & Printed Typography Scale**: **`920 x 356 px`** (`aspect = 2.58:1`, prints at `6.75 x 2.61 in`, scale = **`0.528 pt/px`**).
  - Band headers: `15.5–16 px` (`8.2–8.5 pt` printed) bold `#1A202C`
  - Module/tile labels: `12.5–13.5 px` (`6.6–7.1 pt` printed) bold `#1A202C`
  - Secondary captions: `11.5–12 px` (`6.1–6.3 pt` printed, strictly `>= 6.0 pt` hard floor!)
  - Subscripts/micro-tags: `9.5–10 px` (`5.0–5.3 pt` printed, strictly `>= 4.8 pt`!)

## 2. Unified Palette Contract — Scheme D (`Deep Academic Indigo & Muted Sage`)
- **85%–90% Neutral Skeleton**: Canvas `#FFFFFF`, soft neutral zone `#F6F7FA`, hairline border `#D6DCE5` (`1.0 px`), primary ink & solid arrows `#1A202C`, muted ink `#5E6878`.
- **Hero Accent (Ours)**: Deep Academic Indigo **`#364980`** (border `1.5 px`, soft fill `#EAEFF8`, mid accent `#6C7DA8`).
- **Secondary Positive Accent**: Cool Muted Sage **`#3D7A68`** (soft fill `#E7F2EE`).
- **Contrast / Fragmentation Accent**: Muted Brick **`#A84A3E`** (dashed lines only, soft fill `#F6EAE8` — NEVER paint large pastel-pink/yellow boxes!).

## 3. Mandatory Full-Bleed Equal-Height Grid Contract (`y = 8..348`, `h = 340 px`)
Two side-by-side equal-height zones separated by a `14 px` vertical gutter (outer alignment `x = 10..910`, both spanning `y = 8..348`):

- **Left Zone `(a)` (`x = 10..394`, `w = 384 px`, `y = 8..348`)**: **Paradigm Shift: $O(N^2)$ Silos $\to$ $O(N)$ Frozen Foundation Hub**
  - Clean unboxed bold header at `y = 24`: `(a) O(N²) Silos vs. O(N) Frozen Latent Hub`
  - **Top Mini-Comparison Strip (`x = 14..390, y = 36..106`)**:
    - Left sub-box (`x = 14..176, y = 36..106`, neutral `#F6F7FA` with thin dashed `#A84A3E` border): Miniature tangled $K_5$ graph icon of 5 small nodes with crossed dashed brick lines + 2-line label `O(N²) Pairwise` / `156 bespoke bridges`.
    - Rightward solid charcoal transition arrow (`x = 182..208`).
    - Right sub-box (`x = 214..390, y = 36..106`, crisp Indigo `#364980` border `1.4 px`, soft `#EAEFF8` fill): Clean 1-hub star icon + 2-line label `UniLatent O(N) Hub` / `0 cross-pairs · 0.0 ms LoRA`.
  - **Main Unified Ecosystem Hub (`x = 14..390, y = 116..344`, neutral `#F6F7FA` backdrop, border `#D6DCE5`)**:
    - Central Hero Hub (`cx = 202, cy = 228`, rounded rect `w = 136, h = 84`, Indigo `#364980` border `1.6 px`, `#EAEFF8` fill):
      - `Frozen Backbone B_Θ` (italic serif `B` + subscript `Θ`)
      - `Canonical Space U` (italic serif `U`, Sage badge `#3D7A68`)
      - `53.98M · 156 Routes`
    - Left Column — **2D Image VAEs** (`x = 24..114`, 4 clean equal-height white pills with `#D6DCE5` border, short arrows to center): `FLUX.1`, `SDXL`, `SD 2.1`, `DC-AE 32×`.
    - Right Column — **3D Video VAEs** (`x = 290..380`, 5 clean equal-height white pills with `#D6DCE5` border, short arrows to center): `Wan 2.1 / 2.2`, `MiniMax-H3`, `Hunyuan`, `CogVideoX`, `LTX-2.x / Mochi`.
    - Bottom compact legend bar inside card (`y = 326..340`): `6 Known + 7 Unseen VAEs · Bidirectional 2D↔3D Interoperability`.

- **Right Zone `(b)` (`x = 408..910`, `w = 502 px`, `y = 8..348`)**: **Zero-Decode Visual Transfer Across Modalities & Downstream Tasks**
  - Clean unboxed bold header at `y = 24`: `(b) Zero-Decode Visual Transfer & Ecosystem Reuse`
  - **2×2 Equal-Height Real-Image Grid** (`x = 408..910`, `y = 36..344`, `10 px` horizontal & vertical gutters; each tile `w = 246 px, h = 149 px` with crisp `1 px` `#D6DCE5` frame, real cropped PNG image occupying `y_img = tile_y..tile_y+122` with `preserveAspectRatio="xMidYMid slice"`, and clean neutral white/soft-tint caption bar at bottom `h = 27 px` with bold Indigo/Charcoal label!):
    - **Tile 1 (Top-Left, `x = 408..654, y = 36..185`)**: Embed `/Users/hezihao/Documents/New project/unilatent/paper/teaser_assets/p14_bakery_menu_dcae_flux.png` (real $1024^2$ 1:1 text crop). Bottom caption bar: **`2D 1024² · DC-AE 32× → FLUX.1`** (1:1 text zoom).
    - **Tile 2 (Top-Right, `x = 664..910, y = 36..185`)**: Embed `/Users/hezihao/Documents/New project/unilatent/paper/teaser_assets/wan21_to_ltx23_v05_alpine_train_ours.png` (real 480p moving train frame). Bottom caption bar: **`3D 480p · Wan 2.1 → LTX-2.3 (32×)`**.
    - **Tile 3 (Bottom-Left, `x = 408..654, y = 195..344`)**: Embed `/Users/hezihao/Documents/New project/unilatent/paper/teaser_assets/minimax_h3_to_hunyuan_v01_girl_eggs_ours.png` (real unseen-to-unseen 480p frame). Bottom caption bar: **`Zero-Shot · H3 (ViT) → Hunyuan`**.
    - **Tile 4 (Bottom-Right, `x = 664..910, y = 195..344`)**: Embed `/Users/hezihao/Documents/New project/unilatent/paper/teaser_assets/app2_gen_h3_ours.png` (real genuine 28-step DiT `[Gen] -> 1K SR` frame). Bottom caption bar: **`28-Step H3-DiT [Gen] → 1K SR`**.
  - Add a subtle top-left corner pill tag inside each photo (clean white semi-opaque pill `rx=3`, `11.5 px` bold `#364980`, e.g., `2D 32×→8×`, `3D 8×→32×`, `Unseen→Unseen`, `Real DiT [Gen]`) ONLY if it does not obscure faces/text — or keep photos 100% unobstructed and put clean tags in the bottom caption bar! **Keeping all 4 real photos 100% unobstructed with clean crisp bottom bars is cleaner and higher taste!**

## 4. Explicit Cut List & Safety Checks
- **CUT**: No benchmark score dumps (`34.97 dB`, `0.037 LPIPS`), no equations, no long prose sentences, no dark SaaS header bars, no pastel rainbow boxes, **ZERO internal version/dev tags** (`v8`, `v8.5`, `FM`, `v7`, `exp*`, `ckpt*`), and **ZERO mention of `LatentPrism`**.
- **Single-Source Outputs**: Write `build_teaser.py` inside `paper/diagram_teaser/` that generates:
  1. `paper/diagram_teaser/fig_teaser.svg` (embedding the 4 PNGs as inline `data:image/png;base64,...` so headless Chrome renders them reliably with zero file-path failures!)
  2. `paper/diagram_teaser/layout_spec.json` (complete native vector + image spec for `render_and_audit_diagram.py` to build an editable `.pptx`, including real `"images"` entries pointing to the 4 PNG files!).
