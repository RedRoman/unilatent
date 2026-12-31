<div align="center">

# UniLatent: Scalable Latent Alignment Across Heterogeneous Image and Video VAEs

**Zihao He** &nbsp;·&nbsp; **Songhua Liu**<sup>†</sup>

School of Artificial Intelligence, Shanghai Jiao Tong University
<br>
<code>hzh813009547@gmail.com</code>, <code>liusonghua@sjtu.edu.cn</code> &nbsp;·&nbsp; <sup>†</sup>Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2612.40750-b31b1b.svg)](https://arxiv.org/abs/2612.40750)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-ffd21e.svg)](https://huggingface.co/RedRoman/UniLatent)
[![ModelScope](https://img.shields.io/badge/ModelScope-Mirror-624aff.svg)](https://modelscope.cn/models/redroman/UniLatent)
[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-8b1e3f.svg)](paper_arxiv/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-364980.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab.svg)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](pyproject.toml)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="UniLatent Teaser">
</p>

**UniLatent** is a canonical-space $O(N)$ latent hub that enables pixel-free interoperability across **13 heterogeneous 2D image and 3D video VAEs** (6 pretrained + 7 unseen, 144 composable routes, 116 evaluated) using **anchor-only $O(N)$ onboarding** without non-anchor pairwise training data.

> **Day-0 Zero-Training Ecosystem Updates (Dec 2026)**
> - **MAGI-2 & MAGI-2-TurboVAED (0 training steps)**: [SandAI MAGI-2](https://github.com/SandAI-org/MAGI-2) adopts the unmodified Wan 2.2 video VAE latent space (`48-ch, 16×, 4f`, identical per-channel statistics) with the `107.12M` [`sand-ai/MAGI-2-TurboVAED`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) fast decoder. Using the already-released `adapter_fm_wan22_ema.pt` with **zero retraining**, UniLatent routes all other 12 VAEs into/out of MAGI-2 and decodes via `MAGI-2-TurboVAED` at **42.16–43.51 dB** parity vs. native Wan 2.2 decoding while accelerating decoding by **2.24×** (Ascend 910B3) / **1.37×** (NVIDIA A800, 480p) and achieving **1.35×–1.81×** end-to-end speedup over native `Wan 2.1`, `HunyuanVideo`, and `MiniMax-H3` decoders (see [Section 3](#3-day-0-zero-training-ecosystem-verification-magi-2-turbovaed) below).
> - **LTX-2.5 (0 training steps)**: Lightricks `LTX-2.5` preserves the bit-identical `LTX-2.3` Conv3D video VAE encoder and `128-ch, 32×, 8f` latent space (`max_abs_diff = 0.0` verified across encoder weights and per-channel statistics), making `adapter_fm_ltx23_ema.pt` directly reusable for LTX-2.5 (supporting both the Conv3D decoder and LTX-2.5's optional 1-step Diffusion Decoder).

---

## Highlights

- **Canonical-Space $O(N)$ Hub across 13 Open-Weight VAEs**: Unifies 4-ch/16-ch/32-ch 2D VAEs (`SD 2.1`, `SDXL`, `FLUX.1`, `DC-AE 32×`) and causal 4f/6f/8f/17f 3D video VAEs (`Wan 2.1`, `Wan 2.2`, `CogVideoX`, `HunyuanVideo`, `LTX-Video`, `LTX-2`, `LTX-2.3`, `Mochi-1`, `2.6B MiniMax-H3 ViT`) through one $8\times, 4\text{f}$ canonical space $\mathcal{U}$ (`Wan 2.1` anchor), treating 2D stills as $T=1$ clips.
- **Geometric & Spectral Alignment Triad (with Formal Guarantees)**:
  1. **Analytic Continuous-Phase Basis Cores ($R=4$)**: Resolves causal boundaries and coprime temporal strides (`17f` vs. `4f`, beat cycle $\mathrm{lcm}(17,4)=68\text{f}$) via closed-form fp64 Ridge initialization (`+10.36 dB`), extrapolating cleanly to `137f` (`2.01×` beat cycle, $\le 0.21\text{ dB}$ drift).
  2. **Symmetric Mid-Hierarchy Trunk Grafting vs. Pure-IO**: Runs either Pure-IO (zero host trunk, up to `32.8×` NPU / `18.97×` A800 speedup) or Symmetric Grafting (`+6.04 dB` on H3, `+4.27 dB` across 2D) while executing only `11.5%–44.2%` of full pixel-VAE FLOPs (`55.8%–88.5%` pixel compute skipped).
  3. **Offline 2D/3D-FFT Spectral Pullback**: Precomputes $K=8$ Hutchinson–Rademacher VJP frequency covariances in `< 25 s` per 3D VAE to overcome extreme decoder Jacobian anisotropy (`545.6×` on MiniMax-H3 vs. `1.6×` on Wan 2.1; `+1.89 dB`), backed by unbiasedness, fourth-moment probe convergence, and two-hop error bounds under self-cycle regularization (Propositions 1–2).
- **Frozen Shared Substrate + Mergeable DW-LoRA**: Folding per-codec LoRA into one frozen `53.98M` backbone achieves `0.0 ms` per-layer merged overhead (`1.86 ms`/half A800, `8.01 ms`/half 910B3 hot-swap), `3.14×` backbone compression (`1.68×` including I/O), and `1.85×` smaller backbone storage than small standalone scratch models at compact rank `r=16` (`105.3M` vs. `194.3M`) while winning 3/3 unseen decoding suites.
- **Zero-Decode Ecosystem Reuse & Native $\mathcal{U}$-Compositing**: Drives six unmodified downstream stacks (`23 MB FlashDecoder`, `UltraFlash 1K Video SR`, `5B Wan 2.2 TI2V-5B I2V/V2V`, `SDXL 1024² SDEdit/Inpainting`, `8×/4× Latent Compression`, and `Native 3D+3D / 2D+3D Compositing`), winning **22/31** matched checks by PSNR (median `+1.22 dB`) and **26/31** by LPIPS while accelerating all 3D video bridges (`1.98–4.12×` on Ascend 910B3 NPU; `1.69–2.47×` on NVIDIA A800).

---

## Architecture Overview

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="UniLatent Architecture">
</p>

Each VAE $\mathcal{V}_k$ attaches to the frozen `53.98M` substrate $\mathcal{B}_\Theta = (f_{\text{enc}}, f_{\text{dec}})$ through lightweight interfaces $(I_k, O_k)$ and mergeable DW-LoRA ($\Delta\Theta_k$), trained solely on anchor tuples $(z_k, u^*(x))$ without pairwise non-anchor caches. Any directed pair $(i, j)$ routes zero-shot via $T_{i\to j}(z_i) = g_j(f_i(z_i))$, and heterogeneous 2D/3D latents compose natively inside $\mathcal{U}$ prior to single decoding.

---

## Key Quantitative Results

### 1. Cross-VAE Video (480p) & Image ($1024^2$) Interoperability

| Benchmark Suite | Scope | UniLatent ($O(N)$) Mean | Highlights vs. Matched Baselines |
| :--- | :---: | :---: | :--- |
| **3D Video 480p (8-VAE)** | 56 routes (64 incl. Mochi-1) | **30.63 dB** GT PSNR | `H3 → W21`: **34.97 dB** (`+1.22 dB` vs. $O(N^2)$ PW Spectral, `4.12×` NPU / `2.47×` A800) |
| **Zero-Shot 2-Hop Video** | 42 routes (20 unseen→unseen) | **29.92 dB** (28.94 u→u) | `H3 → W22`: **33.88 dB** (`+0.32 dB` at 480p, `+1.54 dB` at 65f vs. full-budget Matched-Recipe PW) |
| **2D Image $1024^2$** | 30 directed routes | **36.15 dB** (LP `0.0361`) | `FLUX → DC-AE 32×`: **36.35 dB** (`+4.55 dB`, `-76%` LPIPS vs. BiCyc); `FLUX → W21`: **40.54 dB** |
| **Cross-Modal $2\text{D}\leftrightarrow 3\text{D}$** | 40 routes ($t=0$ causal) | **32.09 / 30.02 dB** | 116/144 (`80.6%`) unique intra- & cross-modal routes verified |

### 2. Six Frozen Downstream Ecosystem Applications (Single Shared Substrate)

| Application (Frozen Stack) | Route / Protocol | Matched Baseline | UniLatent ($O(N)$) |
| :--- | :--- | :---: | :---: |
| **App 1**: 23 MB FlashDecoder | H3 / HY / LTX → Flash | 31.44 / 33.01 / 31.18 dB | **33.36 / 34.47 / 32.44 dB** (`414×` smaller, `2.66×` e2e) |
| **App 2**: UltraFlash 1K Video SR | H3 / HY / Cog / LTX | 35.57 / 34.18 / — / 32.39 dB | **35.30 / 36.82 / 35.63 / 32.97 dB** (`30.23 dB` on 28-step `[Gen]`) |
| **App 3A**: 5B Wan 2.2 I2V | FLUX → W22 (OOD-HR / Curated-8) | 22.43 dB / LP `0.146` | 20.17 dB / LP `0.247` (Curated-8: **22.71 dB / LP `0.088`**, higher CLIP-F) |
| **App 3B**: 5B Wan 2.2 V2V | H3 → W22 (`[Enc]` / `[Gen]`) | 29.83 / 19.88 dB | **32.50 dB** (`[Enc]`) / **26.30 dB** (`[Gen]`, `+6.42 dB`) |
| **App 4A**: SDXL $1024^2$ SDEdit | FLUX / DC-AE → SDXL | 24.23 dB | **31.82 / 32.03 dB** (`+7.59 dB`, higher CLIP-T than Oracle) |
| **App 6**: Native $\mathcal{U}$-Compositing | 3D+3D & 2D+3D → $32\times$ LTX-2.3 | 27.68 / 27.61 dB | **28.66 / 28.77 dB** (`+0.98–1.16 dB`, `1.47×/2.79×` broadcast) |

### 3. Day-0 Zero-Training Ecosystem Verification: MAGI-2-TurboVAED

Because [MAGI-2](https://github.com/SandAI-org/MAGI-2) retains the exact Wan 2.2 latent space, our released `adapter_fm_wan22_ema.pt` immediately unlocks cross-VAE decoding with [`sand-ai/MAGI-2-TurboVAED`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) (`107.12M` params vs. `217.16M` native Wan 2.2 decoder) with **zero additional training** (`scripts/eval_magi2_turbovaed.py`, [`results/magi2_turbovaed_zero_train_eval.json`](results/magi2_turbovaed_zero_train_eval.json), [`results/magi2_turbovaed_a800_bench.json`](results/magi2_turbovaed_a800_bench.json)):

| Zero-Training Route (`src → UniLatent → MAGI-2-TurboVAED`) | 480p OOD-HR (12 clips) GT PSNR / SSIM / Alex-LP | vs. TurboVAED Oracle | Parity vs. Native W2.2 Dec | 65f OOD-Long (12 clips) GT / Oracle | InsAVE-4 (4 clips) GT / Oracle | 910B3 E2E Latency (vs. W2.2 Dec / vs. Src Native) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *TurboVAED Oracle (Wan 2.2 latent)* | *41.56 dB / .9838 / .0151* | *—* | *43.17 dB / .0081* | *34.70 dB / —* | *33.96 dB / —* | *914.9 ms (`2.24×` vs. W2.2; A800: `754.5 ms`, `1.37×`)* |
| **Wan 2.1 → MAGI-2-TurboVAED** | **36.72 dB** / .9672 / .0269 | 38.12 dB | 42.64 dB / .0085 | 31.14 / 33.04 dB | — | **1,305 ms** (**1.87×** / **1.36×**) |
| **HunyuanVideo → MAGI-2-TurboVAED** | **35.03 dB** / .9628 / .0336 | 35.98 dB | 42.57 dB / .0087 | 30.21 / 31.76 dB | 29.64 / 31.05 dB | **2,078 ms** (**1.55×** / **1.35×**) |
| **MiniMax-H3 → MAGI-2-TurboVAED** | **33.96 dB** / .9487 / .0466 | 34.70 dB | 42.86 dB / .0101 | 29.40 / 30.65 dB | 28.84 / 29.96 dB | **2,782 ms** (**1.41×** / **1.81×**) |
| **CogVideoX → MAGI-2-TurboVAED** | **33.55 dB** / .9550 / .0377 | 34.22 dB | 42.16 dB / .0096 | — | — | **1,995 ms** (**1.57×** / —) |
| **LTX-2.3 / 2.5 → MAGI-2-TurboVAED** | **32.43 dB** / .9363 / .0653 | 33.02 dB | 43.51 dB / .0082 | 28.64 / 29.65 dB | 28.46 / 29.44 dB | **1,936 ms** (**1.59×** / 0.12×) |
| **Mochi-1 (Pure-IO) → MAGI-2-TurboVAED** | **22.98 dB** / .8239 / .2365 | 23.11 dB | 43.39 dB / .0115 | — | — | **1,502 ms** (**1.76×** / —) |

*Dual-hardware standalone `MAGI-2-TurboVAED` decode benchmark: **914.9 ms** vs. `2,050.3 ms` (**2.24×**) on Ascend 910B3 (480p 33f); **754.5 ms** vs. `1,033.9 ms` (**1.37×**) at 480p 33f and **1,757.3 ms** vs. `2,331.6 ms` (**1.33×**) at 720p 33f on NVIDIA A800-80GB.*

---

## Repository Structure

```text
unilatent/
├── src/unilatent/          # Frozen shared substrate, phase cores, symmetric grafting & LoRA modules
├── scripts/                # Pretraining, anchor-only onboarding, ablations, NPU/A800 & App 1-6 benchmarks
├── results/                # Verified JSON evaluation summaries & statistical bootstrap audits
├── assets/                 # Visual assets & temporal support profiles
├── paper_arxiv/            # arXiv preprint LaTeX source, custom style & compiled PDF
├── pyproject.toml          # Package configuration
└── LICENSE                 # MIT License
```

---

## Pretrained Weights

Official weights (frozen `53.98M` spatiotemporal substrate, anchor `Wan 2.1` state, all 12 per-VAE adapters/DW-LoRAs, and 27 temporal support profiles; `2.58 GiB` total, pure EMA checkpoints with SHA-256 verification) are hosted on Hugging Face **[`RedRoman/UniLatent`](https://huggingface.co/RedRoman/UniLatent)** and mirrored bit-identically on ModelScope **[`redroman/UniLatent`](https://modelscope.cn/models/redroman/UniLatent)**:

```bash
# Option A: Hugging Face
pip install -U huggingface_hub
hf download RedRoman/UniLatent --local-dir ./unilatent_weights

# Option B: ModelScope (fast mirror for China mainland)
pip install -U modelscope
modelscope download --model redroman/UniLatent --local_dir ./unilatent_weights
```

To download only the shared substrate and selected VAE adapters:

```bash
hf download RedRoman/UniLatent \
  --include "config.json" "substrate/*" "support_profiles/*" \
            "adapters/adapter_fm_minimax_h3_ema.pt" \
            "adapters/adapter_fm_wan22_ema.pt" \
  --local-dir ./unilatent_weights
```

*(Only UniLatent's own substrate, adapter/LoRA weights, and support profiles are distributed; upstream base VAEs should be obtained from their official releases.)*

---

## Installation

```bash
git clone https://github.com/RedRoman/unilatent.git
cd unilatent
pip install -e .
```

Requires Python 3.10+, PyTorch 2.2+, `diffusers >= 0.34`, `einops`, `lpips`, `scipy`, and `Pillow`. Tested on both **NVIDIA A800-80GB GPUs** (CUDA) and **Huawei Ascend 910B3 NPUs** (CANN / `torch_npu`).

### Key Scripts

- **Core Model**: [`src/unilatent/model_fm.py`](src/unilatent/model_fm.py) (dual-half `53.98M` frozen substrate, continuous-phase Ridge aligner, symmetric grafting interfaces, mergeable DW-LoRA).
- **Training & Anchor-Only Onboarding**: [`scripts/train_fm_gate.py`](scripts/train_fm_gate.py).
- **3D/2D & Downstream Benchmarks**: [`scripts/eval_v85_fast_3d.py`](scripts/eval_v85_fast_3d.py), [`scripts/eval_phase3_apps_dh.py`](scripts/eval_phase3_apps_dh.py), [`scripts/exp_crossmodal_2d3d.py`](scripts/exp_crossmodal_2d3d.py), [`scripts/eval_magi2_turbovaed.py`](scripts/eval_magi2_turbovaed.py) (Day-0 zero-training MAGI-2 / TurboVAED suite).
- **Controlled Ablations & Cross-Hardware Profiling**: [`scripts/eval_r6_expA_w1.py`](scripts/eval_r6_expA_w1.py), [`scripts/eval_r6_expB_w3.py`](scripts/eval_r6_expB_w3.py), [`scripts/measure_graft_trunk_accounting.py`](scripts/measure_graft_trunk_accounting.py), [`scripts/bench_nvidia_a800_full.py`](scripts/bench_nvidia_a800_full.py).

All verified evaluation JSON logs reported in the paper are archived in [`results/`](results/).

---

## Citation

If you find UniLatent useful in your research, please cite:

```bibtex
@article{he2026unilatent,
  title={UniLatent: Scalable Latent Alignment Across Heterogeneous Image and Video VAEs},
  author={He, Zihao and Liu, Songhua},
  journal={arXiv preprint arXiv:2612.40750},
  year={2026}
}
```
