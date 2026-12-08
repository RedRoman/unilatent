# UniLatent: A Pretrained Invariant Latent Backbone for Plug-and-Play Cross-VAE Interoperability

**A unified pretrained visual latent backbone ($\mathcal{B}_\Theta$) that maps heterogeneous 2D image and 3D video VAEs into a single shared canonical invariant space $\mathcal{U}$ via lightweight plug-in Interfaces & Endpoints (`0.65M–2.14M` per side).**

## Core Idea

Instead of training $O(N^2)$ pairwise transcoders or relying on zero-parameter analytical pivots with heavy adapters, **UniLatent** pretrains a single shared **Asymmetric High-Band Invariant Backbone** $\mathcal{B}_\Theta = (\mathcal{B}_{\text{enc}}, \mathcal{B}_{\text{dec}})$ grounded by a lossless pixel anchor $\mathcal{A}_{\text{pix}\to u}$.

Once frozen, onboarding any **completely unseen VAE** requires:
- **Zero paired data** with existing VAEs (only the new VAE's own latents + raw media aligned to the frozen backbone's canonical anchor $u^*(x)$),
- **Ultra-lightweight Pure-IO plug-ins** (`0.65M–2.14M` per side, no backbone LoRA needed),
- **50–200 samples & 4–6 minutes** on a single accelerator to unlock zero-shot many-to-many interoperability across the entire ecosystem.

## Phase-1 Verified Highlights (`1024x1024` OOD, 5 Heterogeneous VAEs)

Evaluated across `SD 2.1 (4ch, 8x)`, `SDXL (4ch, 8x)`, `FLUX.1 (16ch, 8x)`, `Wan 2.2 (48ch, 16x 3D residual)`, and `DC-AE 32x (32ch, 32x)` under strict leave-one-out hold-out protocols (see [`docs/phase1_pilot_report.md`](docs/phase1_pilot_report.md)):

- **Breaking Lowest-Common-Denominator Collapse (`v1 -> v2`)**: Switching from symmetric cross-VAE alignment + token LayerNorm to **Asymmetric High-Band Anchor** (`PixelUnshuffle(8)` anchor + amplitude-preserving `6*tanh(u/6)` + `C_u=64` + 2D-FFT alignment) boosts 12-way interoperability by **+3.5 to +4.7 dB** and halves LPIPS (e.g., `wan22->sd21`: `27.90 -> 32.51 dB / 0.093 LPIPS`; `sd21->flux1`: `28.48 -> 32.81 dB`).
- **Few-Shot Unseen-VAE Onboarding (`Pure-IO`, 0 cross-VAE pairs)**:
  - Unseen `FLUX.1` (`0.65M/side`, `N=200`, `6.1 min`): **30.37 dB / 0.156 LPIPS** zero-shot 8-way mean (`flux1->sd21` **32.08 dB**, `flux1->wan22` **31.65 dB**), beating matched `DCT48` pivot by **+5.44 dB** and from-scratch Pairwise by **+1.7 to +4.6 dB** in the `N=50–200` regime.
  - Unseen extreme `DC-AE 32x` (`2.14M/side`, `N=200`, `6.0 min`): `dcae32->flux1` **27.46 dB / 0.207 LPIPS**, beating from-scratch Pairwise (`6.5M` / `22.6M`) by **+3.86 / +4.22 dB** (cutting LPIPS in half) and beating `DCT48` 8-way mean by **+6.56 dB** (`28.55 dB` vs `21.99 dB` at `N=2048`).
- **Killer App 1 — Zero-Decode Native Cross-Model Latent Compositing inside $\mathcal{U}$**:
  - `Unseen FLUX.1 (200-shot) + SDXL -> FLUX.1`: **31.71 dB / 0.111 LPIPS** (`56 ms`, **+9.27 dB** over v1)
  - `Unseen FLUX.1 (8x 2D) + Wan 2.2 (16x 3D) -> FLUX.1`: **32.59 dB / 0.076 LPIPS** (`56 ms`)
  - Triple-Heterogeneous `Unseen FLUX.1 (8x) + DC-AE (32x) -> Wan 2.2 (16x)`: **31.52 dB / 0.939 SSIM / 0.101 LPIPS** (`62 ms`, zero pixels decoded)
- **Killer App 2 — Zero-Decode Ecosystem Borrowing (`Unseen FLUX.1 -> Frozen SDXL Base SDEdit`)**:
  - Few-shot `FLUX.1` (`200` samples, `6.1 min`, `1.295M` plug-in) routed zero-decode into frozen `SDXL Base` UNet matches Pixel Round-Trip SDEdit at **31.87 dB / 0.9653 SSIM / 0.0843 LPIPS** (`3.78x` faster bridge).

## Phase-2 Verified Highlights (ONE Single Frozen `63.65M` Unified 2D+3D Backbone Across 9 Heterogeneous VAEs)

Evaluated across **6 known VAEs** (`Wan 2.1`, `Wan 2.2`, `CogVideoX`, `SD 2.1`, `SDXL`, `DC-AE 32x`) + **3 strictly held-out unseen VAEs** (**Unseen 2D `FLUX.1`**, **Unseen 3D 2.6B `MiniMax-H3`** 16s×17f coprime, **Unseen 3D `LTX-2.3`** 32s×8t causal lag) on `480×832×33f` OOD-HR, `256²×65f` OOD-Long, and `1024²` 2D OOD (see [`docs/phase2_unified_report.md`](docs/phase2_unified_report.md)):

- **Bidirectional 2D <-> 3D Positive Transfer**: One single frozen `63.65M` `Unified 2D+3D` backbone beats pure-3D on 3D Pixel Anchor (**+2.91 dB / -20.8% LPIPS**), matches/beats pure-3D on all Unseen 3D `MiniMax-H3` (`N=32/128/1024`) and `LTX-2.3` (`N=128/1024`) 8-way means & 65f long-video generalization (with **4%–12% lower LPIPS**), AND beats Phase-1 pure-2D on Unseen 2D `FLUX.1` (**30.38 / 30.68 dB**, **-5.8% to -12.3% LPIPS**).
- **3D Zero-Pair Onboarding Beats Matched Paired From-Scratch Baselines (`pw3d_v2`) Across ALL Budgets (`N=32 / 128 / 1024`)**: With 3× fewer parameters (`4.55M / 6.36M` Pure-IO vs `15.05M / 15.95M` paired), zero cross-VAE paired data, and unlocking all 8 routes simultaneously:
  - Unseen `MiniMax-H3 -> Wan 2.1`: **24.50–25.03 dB / tPSNR 35.00** vs `pw3d_v2` `24.23 dB / tPSNR 33.30` (65f: **22.29 dB** vs `21.28 dB`, **+1.01 dB**; `N=128` already beats `pw3d_v2 N=1024`!).
  - Unseen `LTX-2.3 -> Wan 2.1`: **22.65–23.56 dB / LPIPS 0.348–0.354** vs `pw3d_v2` `21.59 dB / LPIPS 0.450` (**+1.06 to +1.97 dB / -21% to -23% LPIPS**); reverse `Wan 2.1 -> LTX-2.3`: **21.93 dB** vs `21.23 dB` (**+0.70 dB**).
- **Phase-2 Application Suite (ALL powered by the SAME frozen `63.65M` checkpoint)**:
  - **App A — 23 MB (`5.86M`) `FlashDecoder` Cloud-to-Edge Hot-Swap (`480×832×33f`)**: Unseen 2.6B `MiniMax-H3` (`N=1024`) achieves **24.83 dB / SSIM 0.817 / tPSNR 35.25** in **618 ms** vs `5,023 ms` native decode (**8.13× end-to-end speedup**, **413.6× smaller decoder**); `CogVideoX` **27.90 dB** (**4.22× faster, 21.1× smaller**); `Wan 2.2` **26.66 dB** (**3.32× faster, 94.7× smaller**).
  - **App B — Zero-Decode Native Spatiotemporal & Cross-Modal Compositing (`480×832×33f`)**: 3D Unseen `MiniMax-H3` + 3D `Wan 2.1` $\to$ `Wan 2.1` **26.14 dB / SSIM 0.864** (`174 ms`); **Cross-Modal 2D Unseen `FLUX.1` Image + 3D `Wan 2.1` Moving Video $\to$ `Wan 2.1`** achieves **28.11 dB / SSIM 0.893 / tPSNR 38.91** (`box`) and **27.77 dB / SSIM 0.898 / tPSNR 39.80** (`split`) in `136 ms`!
  - **App C — Unified Zero-Decode 2D SDEdit (`1024×1024`)**: Unseen `FLUX.1 -> Frozen SDXL Base` reaches **31.49 dB / SSIM 0.9612 / LPIPS 0.0954** vs Pixel Round-Trip (`3.55×` faster bridge).

## Repository Layout

```text
unilatent/
├── src/unilatent/         # SharedInvariantBackbone (v1/v2/3D), SupportGuidedTemporalAligner, Pure-IO plug-ins
├── scripts/               # Phase-1 & Phase-2 pretraining, onboarding, baselines & Killer Apps evaluators
├── results/phase2/        # Verified Phase-2 quantitative JSON summaries
├── docs/                  # Phase-1 & Phase-2 experimental reports
└── visual_qc/             # Local visual quality-control strips (ignored by git)
```
