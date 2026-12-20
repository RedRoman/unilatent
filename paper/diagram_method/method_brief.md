# UniLatent Figure 2 Method Architecture Brief (v2 — Surgical Redraw of Col 1 Source Interface & Symmetric Col 4 Target Endpoint)

## 1. Exact User Refinement Over v1 (`build_method.py` / `fig_method.svg`)
- **What stays intact**: The overall 4-column Scheme D architecture, breathing rhythm (`~100` words, `0` text-only cards), **Col 2 (`2. Frozen Backbone B_Θ`: Folded LoRA matrix merge + 3-tier pyramid + residual skip `u = u_lin + Δu`)**, **Col 3 (`3. Canonical Space U`: 2.5D normalized anchor lattice + `T_{i→j} = g_j ∘ f_i` + 3-tile `Native U-Compositing`)**, and **Slim Bottom Training-Only Supervision Ribbon (`Zero-Pair Onboarding`, `Stage 1: Spectral Pullback`, `Stage 2: Perceptual & [Gen]`)** are already clean and verified!
- **What MUST be redrawn (User feedback: "框图的 source interface 那一块也要重绘一下，ai味有点重")**:
  - **Root cause of "AI 味" in Col 1 (`1. Source Interface I_i`) and its mirror in Col 4 (`4. Target Endpoint g_j`)**:
    1. `Phase Basis` used 4 floating cartoon lollipop circles hanging on skinny S-curves over pill blobs (`o~~~o~~~o~~~o`).
    2. `Trunk Graft` used a literal cartoon high-school electrical circuit toggle switch (`h_in —o/ o— ||`) and a capacitor/battery `||` symbol for `Concat`!
  - **Clean, Authoritative ML/CVPR Architecture Redraw for Col 1 (`1. Source Interface I_i`, `x = 16..206`)**:
    1. **Top (`z_i`, 2D/3D)**: Keep the crisp isometric 3D latent tensor cube `z_i` (`2D / 3D`), cleanly centered with subtle arrow downward splitting into the **Phase Basis** path (always active) and the **Mid-Hierarchy Trunk Graft** path (dashed optional host-decoder prefix).
    2. **Middle — `Phase Basis` (Authentic Continuous-Phase Temporal Lattice Alignment — ZERO lollipops or squiggly wires!)**:
       - Draw a **clean, crisp 2-row spatiotemporal stride-alignment grid** inside a whisper-clean flat container (or borderless subtle `#FFFFFF` card with `0.8 px` `#D6DCE5` border):
         - **Top row**: 3 unevenly spaced source frame/phase bars (muted slate `#6C7DA8` ticks on a fine timeline rail, depicting heterogeneous codec strides like `17f`/`8f`)
         - **Center**: crisp thin linear projection rays (straight orthogonal/diagonal lines — NO wiggly loops!) mapping source slots onto canonical phase centers
         - **Bottom row**: 4 evenly spaced canonical target bars (crisp Indigo `#364980` ticks, representing aligned `R=4` phase lattice) exiting cleanly right/down as **`u_lin`**!
       - Clean title above: **`Phase Basis`** (bold `#1A202C`).
    3. **Bottom — `Trunk Graft` (Authentic Neural Feature-Pyramid Mid-Layer Tap + Tensor Concat — ZERO electrical light switches or battery icons!)**:
       - Draw a **standard deep-learning feature-pyramid decoder prefix** (3 cleanly stepped/widening light-slate vertical trapezoid/feature-map bars representing frozen host-VAE prefix layers, shaded subtly `#ECEFF4 -> #DCE4F2` with a dashed `#6C7DA8` outline indicating *optional* mid-hierarchy tap `h_in`)!
       - `h_in` (dashed optional arrow) and `u_lin` (solid arrow) meet cleanly at a **crisp neural channel-concatenation block**: two flush adjacent vertical feature-channel bars (slate `h_in` + solid Indigo `u_lin`, cleanly labeled **`[h_in, u_lin]`** or **`Concat`** — real ML tensor concatenation notation, zero electrical `||` capacitor glyphs!), exiting right into Col 2!
  - **Symmetric Clean ML Redraw for Col 4 (`4. Target Endpoint g_j`, `x = 708..904`)**:
    - Replace the matching cartoon electrical switch and upside-down lollipop chain in Col 4 with exact clean neural mirrors of Col 1:
      - Top: `Shared f_dec [W_j]` (crisp neural decoder block with merged `W_j` tag)
      - Middle-Upper: **`Symmetric Graft`** — clean mirrored 3-step dashed optional target-encoder tail feature pyramid (narrowing back toward target resolution, zero circuit switches!)
      - Middle-Lower: **`Phase Aligner`** — clean mirrored 2-row canonical-to-target stride alignment grid (4 even Indigo slots projecting linearly to target codec slots, zero lollipops!)
      - Bottom: Isometric Target Latent Cube **`ẑ_j`** fanning cleanly to `Decoders · 1K SR · Editors / DiT`.

## 2. Hard Quantitative & Aesthetic Guardrails
- Keep `build_method_v2.py` generating `fig_method_v2.svg` (`viewBox="0 0 920 412"`) and `method_v2_layout_spec.json` (`>= 1000` native editable objects, verified clean via `export_spec_to_pptx`).
- Do NOT overwrite `build_method.py` or `fig_method.svg` yet so we can present a clean before/after comparison!
- Strict gates (`render_and_audit_diagram.py --mode method --width-in 6.75`):
  - Total words **`<= 112`** (target `90–108`);
  - `text_only_cards_count == 0` (ZERO `TEXT_ONLY_CARD_STACK`);
  - `min_any_pt >= 6.0 pt` (`>= 11.4 px`);
  - `blank_void_area_frac == 0.0`, zero collisions, zero internal dev IDs, `warnings: []`!
  - Logic fidelity (`L1`–`L4`): solid inference path strictly separates from dashed training-only supervision; optional trunk graft cleanly styled as dashed host-VAE prefix tap; exact symbols (`I_i`, `B_Θ`, `U`, `g_j`, `z_i`, `u_lin`, `h_in`, `W_k = W_0 + (α/r) B_k A_k` with **upright numeral `0` in `W_0`** so it never resembles letter `o`!, `Δu`, `u`, `T_{i→j} = g_j ∘ f_i`, `u_A`, `u_B`, `u_mix`, `f_dec`, `W_j`, `ẑ_j`, `z_k`, `u*`, `δᵀ Ḡ_k δ`).
