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

## Repository Layout

```text
unilatent/
├── src/unilatent/         # SharedInvariantBackbone (v1/v2/3D), Pure-IO & Split-LoRA plug-ins, data & losses
├── scripts/               # Phase-1 & Phase-2 pretraining, onboarding, baselines & application evaluators
├── docs/                  # Phase-1 Go/No-Go report & experimental logs
└── visual_qc/             # Local visual quality-control strips (ignored by git)
```
