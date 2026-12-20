"""
UniLatent-FM v8 Complete 1:1 LatentPrism Parity, Resource Accounting, and Downstream Ecosystem Suite.

Runs modularly via `--tasks` (can be split across multiple NPUs in parallel!):
  - core_2d   : 512^2 ID & 1024^2 OOD-HR full 6x6 directed matrix (vs_gt & vs_oracle, Alex & VGG LPIPS)
                + 32 Native 1024^2 High-Res Stills (curated_v8/curated_2d_32.json, LatentPrism Table 11 parity!)
  - core_3d   : 480p OOD-HR (12 clips, 33f) full 9-VAE directed matrix (64 routes, vs_gt & vs_oracle, Alex & VGG,
                plus Clip 05 fast-motion & Clip 00 odd-even frame gap audits)
                + 65f OOD-Long (12 clips, 65f)
                + InsAVE-4 Bright Daylight Benchmark (00024/00052/00208/00256_original.mp4)
  - resources : Isolated single-route Peak NPU HBM, parameter breakdown, 0.0ms LoRA merge proof,
                910B3 pure bridge vs PixelRT (D_src + E_tgt) latency & speedup
  - flash_sr  : App 1: 23MB Edge FlashDecoder Hot-Swap @ 480p (all 6 non-anchor video VAEs + E2E speedup)
                App 2: Frozen UltraFlash 1K Video SR ([Enc] 6 source VAEs + genuine 28-step H3 DiT [Gen]!)
  - ti2v_5b   : App 3A: Frozen 5B Wan 2.2 TI2V-5B Zero-Decode 2D->3D I2V (FLUX->Wan2.2, 8x3=24 rollouts!)
                App 3B: Frozen 5B Wan 2.2 TI2V-5B Zero-Decode 3D->3D V2V (H3->Wan2.2, [Enc] 6x3=18 + [Gen] 8x2=16!)
  - edit_comp : App 4A: Frozen SDXL 1.0 Base 1024^2 SDEdit (FLUX & DC-AE32 -> SDXL)
                App 4B: Masked Latent Inpainting (1024^2 Frozen SDXL + 512^2 Frozen SD 2.1)
                App 4C: 3D-to-2D Cross-Frame V2V Editing (H3/Hunyuan/CogVideoX -> SD 2.1)
                App 5 : 8x 2D (FLUX->U->DC-AE32->U->FLUX) & 4x 3D (Wan->U->LTX-2.3->U->Wan) Zero-Decode Compression
                App 6 : UniLatent Exclusive Killer App: Native Cross-Model Latent Compositing inside U
                        (3D+3D H3+Wan & Hunyuan+LTX-2.3, Cross-Modal 2D FLUX + 3D Wan, 2D+2D FLUX+DCAE32->SDXL)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", message="An output with one or more elements was resized")
warnings.filterwarnings("ignore", message="TypedStorage is deprecated")
warnings.filterwarnings("ignore", message="Cannot create tensor with interal format")
os.environ.setdefault("TORCH_HOME", "/cache/zihaohe/torch_home_iqa_r4")

import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
INSAVE_DIR = Path("/cache/cici/insave_benchmark/datasets/InsAVE-eval")
for p_ins in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from eval_phase3_apps_dh import (
    CURATED_DIR,
    load_curated_image,
    load_curated_video,
    save_annotated_strip,
    save_side_by_side_mp4,
)
from eval_phase3_full_matrix import parse_plugin_specs
from train_fm_gate import (
    GRAFT_DEC_2D_WAN,
    GRAFT_DEC_3D_WAN,
    GRAFT_ENC_2D_WAN4X,
    GRAFT_ENC_3D_WAN4X,
    _load_merged_adapter_bundle,
    load_fm_foundation,
)
from train_v3_quality_gate import _load_p1_2d_v3
from train_v4_sharp_gate import _fft_grid_peaks_2d
from unilatent.data_3d import (
    VAE_SPECS_3D,
    compute_video_metrics,
    decode_video_latents_bs1,
    get_or_cache_2d_oracle,
    get_or_cache_video_oracle,
    load_3d_vae_decoder,
    load_video_cache,
)
from unilatent.data_and_loss import (
    compute_image_metrics,
    decode_latents_batched,
    load_vae_decoder_for_eval,
)
from unilatent.model_fm import prepare_h3_graft_vae
from unilatent.model_v4_sharp import get_v4_temporal_align_ctx


DEFAULT_V8_PLUGINS = [
    "minimax_h3=runs/fm_adapters_v8/adapter_fm_minimax_h3_ema.pt",
    "wan22=runs/fm_adapters_v8/adapter_fm_wan22_ema.pt",
    "hunyuan=runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt",
    "cogvideox=runs/fm_adapters_v8/adapter_fm_cogvideox_ema.pt",
    "flux1=runs/fm_adapters_v8/adapter_fm_flux1_ema.pt",
    "dcae32=runs/fm_adapters_v8/adapter_fm_dcae32_ema.pt",
    "sdxl=runs/fm_adapters_v8/adapter_fm_sdxl_ema.pt",
    "sd21=runs/fm_adapters_v8/adapter_fm_sd21_ema.pt",
    "ltx23=runs/fm_adapters_v8/adapter_fm_ltx23_ema.pt",
    "mochi1=runs/fm_adapters_v8/adapter_fm_mochi1_ema.pt",
    "ltx2=runs/fm_adapters_v8/adapter_fm_ltx2_ema.pt",
    "ltx_video=runs/fm_adapters_v8/adapter_fm_ltx_video_ema.pt",
]


def atomic_json_write(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.partial")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.rename(path)


def clear_npu() -> None:
    gc.collect()
    torch.npu.empty_cache()


def compute_img_metrics_dual(
    pred: torch.Tensor,
    gt: torch.Tensor,
    lp_alex: lpips.LPIPS,
    lp_vgg: Optional[lpips.LPIPS],
    device: torch.device,
) -> Dict[str, float]:
    m = compute_image_metrics(pred, gt, lp_alex, device, batch_size=2)
    out = {"psnr": round(float(m["psnr"]), 2), "ssim": round(float(m["ssim"]), 4), "lpips": round(float(m["lpips"]), 4)}
    if lp_vgg is not None:
        mv = compute_image_metrics(pred, gt, lp_vgg, device, batch_size=1)
        out["lpips_vgg"] = round(float(mv["lpips"]), 4)
    return out


def compute_vid_metrics_dual(
    pred: torch.Tensor,
    gt: torch.Tensor,
    lp_alex: lpips.LPIPS,
    lp_vgg: Optional[lpips.LPIPS],
) -> Dict[str, float]:
    m = compute_video_metrics(pred, gt, lp_alex)
    out = {
        "psnr": round(float(m["psnr"]), 2),
        "ssim": round(float(m["ssim"]), 4),
        "tpsnr": round(float(m["tpsnr"]), 2),
        "lpips": round(float(m["lpips"]), 4),
    }
    if lp_vgg is not None:
        mv = compute_video_metrics(pred, gt, lp_vgg)
        out["lpips_vgg"] = round(float(mv["lpips"]), 4)
    # Temporal LPIPS stability (frame-to-frame LPIPS diff vs GT frame-to-frame LPIPS)
    dev = next(lp_alex.parameters()).device
    n_clips, _, tt, hh, ww = pred.shape
    step = max(1, tt // 8)
    f_idx = list(range(0, tt - 1, step))
    tlp_vals = []
    with torch.no_grad():
        for i in range(n_clips):
            p_a = pred[i, :, f_idx].permute(1, 0, 2, 3).to(dev)
            p_b = pred[i, :, [f + 1 for f in f_idx]].permute(1, 0, 2, 3).to(dev)
            g_a = gt[i, :, f_idx].permute(1, 0, 2, 3).to(dev)
            g_b = gt[i, :, [f + 1 for f in f_idx]].permute(1, 0, 2, 3).to(dev)
            lp_p = lp_alex(p_a, p_b).flatten()
            lp_g = lp_alex(g_a, g_b).flatten()
            tlp_vals.append(float((lp_p - lp_g).abs().mean().item()))
    out["tlpips"] = round(float(np.mean(tlp_vals)), 4)
    return out


class V8Runtime:
    """Memory-disciplined runtime manager for UniLatent-FM v8 merged-LoRA adapters & selective graft VAEs."""

    def __init__(self, pretrain_dir: Path, plugin_specs: List[str], device: torch.device):
        self.device = device
        self.backbone, self.known_plugins, self.cfg = load_fm_foundation(pretrain_dir, device)
        avail_specs = [s for s in plugin_specs if Path(s.split("=", 1)[1]).exists()]
        adapter_paths = parse_plugin_specs(avail_specs)
        self.plugins, self.f_encs, self.f_decs, self.merge_check = _load_merged_adapter_bundle(
            self.backbone, self.known_plugins, adapter_paths, self.cfg, device
        )
        self.k_t = int(self.cfg["k_t"])
        self.attached_vaes: Dict[str, object] = {}
        self._ctx_cache: Dict[Tuple[str, str, int], Optional[Dict[str, torch.Tensor]]] = {}
        print(f"[V8Runtime] Loaded {len(self.plugins)} VAEs (0.0ms merged LoRA): {sorted(self.plugins.keys())}", flush=True)

    def get_ctx(self, vae: str, direction: str, t_phys: int) -> Optional[Dict[str, torch.Tensor]]:
        if t_phys <= 1:
            return None
        key = (vae, direction, int(t_phys))
        if key not in self._ctx_cache:
            self._ctx_cache[key] = get_v4_temporal_align_ctx(vae, direction, int(t_phys), self.device, k_t=self.k_t)
        return self._ctx_cache[key]

    def detach_all_grafts(self) -> None:
        for pl in self.plugins.values():
            pl.attach_graft_vae(None)
            pl.attach_anchor_vae(None)
            if hasattr(pl.interface, "_last_f_mid"):
                pl.interface._last_f_mid = None
            if hasattr(pl.endpoint, "_last_f_mid"):
                pl.endpoint._last_f_mid = None
        self.attached_vaes.clear()
        clear_npu()

    def attach_only(self, vaes_needed: List[str], for_3d: bool) -> Dict[str, object]:
        """Attach ONLY the frozen mid-hierarchy graft VAEs required for `vaes_needed` to minimize HBM."""
        self.detach_all_grafts()
        need_anchor = False
        for v in sorted(set(vaes_needed)):
            if v not in self.plugins or v == "wan21":
                continue
            pl = self.plugins[v]
            ge, gd = pl.graft_enc, pl.graft_dec
            if not ge and not gd:
                continue
            is_3d_pl = (ge in (("wan22_8x", "h3_vit18") + GRAFT_ENC_3D_WAN4X)) or (gd in GRAFT_DEC_3D_WAN)
            if for_3d and (not is_3d_pl) and v != "wan22":
                continue
            if (not for_3d) and is_3d_pl and v != "wan22":
                continue
            if ge or (gd and gd != "wan4x_h3_t2"):
                if is_3d_pl:
                    ad = load_3d_vae_decoder(v, device=self.device, dtype=torch.bfloat16)
                    if ge in ("h3_vit18", "h3_vit18_wan4x_t2"):
                        prepare_h3_graft_vae(ad, k_layers=18, trim_unused=True)
                    else:
                        ad.model.requires_grad_(False).eval()
                else:
                    ad = load_vae_decoder_for_eval(v, device=self.device, dtype=torch.bfloat16)
                    ad.model.requires_grad_(False).eval()
                pl.attach_graft_vae(ad)
                self.attached_vaes[v] = ad
            if (ge in (GRAFT_ENC_2D_WAN4X + GRAFT_ENC_3D_WAN4X)) or (gd in (GRAFT_DEC_2D_WAN + GRAFT_DEC_3D_WAN)):
                need_anchor = True

        if need_anchor:
            ad_w = load_3d_vae_decoder("wan21", device=self.device, dtype=torch.bfloat16)
            ad_w.model.requires_grad_(False).eval()
            self.attached_vaes["__anchor_wan21__"] = ad_w
            for v in sorted(set(vaes_needed)):
                if v in self.plugins:
                    pl = self.plugins[v]
                    if (pl.graft_enc in (GRAFT_ENC_2D_WAN4X + GRAFT_ENC_3D_WAN4X)) or (pl.graft_dec in (GRAFT_DEC_2D_WAN + GRAFT_DEC_3D_WAN)):
                        pl.attach_anchor_vae(ad_w)
        return self.attached_vaes

    def offload_to_cpu(self) -> None:
        self.detach_all_grafts()
        self.backbone.to("cpu")
        for d in (self.plugins, self.f_encs, self.f_decs):
            for m in d.values():
                m.to("cpu")
        clear_npu()

    def reload_to_npu(self) -> None:
        self.backbone.to(self.device)
        for d in (self.plugins, self.f_encs, self.f_decs):
            for m in d.values():
                m.to(self.device)

    @torch.no_grad()
    def encode_u(self, src: str, z: torch.Tensor, t_phys: int) -> torch.Tensor:
        z5 = z.unsqueeze(2) if z.ndim == 4 else z
        z5 = z5.to(self.device, dtype=torch.bfloat16)
        ctx = self.get_ctx(src, "to_canon", t_phys)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            return self.plugins[src].encode(self.f_encs[src], z5, t_phys=t_phys, align_ctx=ctx)

    @torch.no_grad()
    def decode_u(self, tgt: str, u: torch.Tensor, t_phys: int) -> torch.Tensor:
        ctx = self.get_ctx(tgt, "from_canon", t_phys)
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            return self.plugins[tgt].decode(self.f_decs[tgt], u, t_phys=t_phys, align_ctx=ctx)

    @torch.no_grad()
    def translate(self, src: str, tgt: str, z: torch.Tensor, t_phys: int, timed: bool = False) -> Tuple[torch.Tensor, float]:
        z5 = z.unsqueeze(2) if z.ndim == 4 else z
        z5 = z5.to(self.device, dtype=torch.bfloat16)
        ctx_s = self.get_ctx(src, "to_canon", t_phys)
        ctx_t = self.get_ctx(tgt, "from_canon", t_phys)
        if timed:
            torch.npu.synchronize()
            t0 = time.perf_counter()
        with torch.amp.autocast("npu", dtype=torch.bfloat16):
            u = self.plugins[src].encode(self.f_encs[src], z5, t_phys=t_phys, align_ctx=ctx_s)
            zt = self.plugins[tgt].decode(self.f_decs[tgt], u, t_phys=t_phys, align_ctx=ctx_t)
        ms = 0.0
        if timed:
            torch.npu.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
        return (zt[:, :, 0] if z.ndim == 4 else zt), ms

    def run_lowmem_decode(self, keep_ad, fn):
        for pl in self.plugins.values():
            if hasattr(pl.interface, "_last_f_mid"):
                pl.interface._last_f_mid = None
            if hasattr(pl.endpoint, "_last_f_mid"):
                pl.endpoint._last_f_mid = None
        offloaded, seen = [], set()

        def _off(m_obj):
            if m_obj is None or id(m_obj) in seen:
                return
            seen.add(id(m_obj))
            p0 = next(m_obj.parameters(), None)
            if p0 is not None and p0.device.type != "cpu":
                m_obj.to("cpu")
                offloaded.append(m_obj)

        for ad_g in self.attached_vaes.values():
            if ad_g is not keep_ad:
                _off(ad_g.model)
        _off(self.backbone)
        for d in (self.plugins, self.f_encs, self.f_decs):
            for m_x in d.values():
                _off(m_x)
        clear_npu()
        try:
            return fn()
        finally:
            for m_x in offloaded:
                m_x.to(self.device)
            clear_npu()


# ==============================================================================
# TASK 1: CORE 2D MATRICES (512^2 ID + 1024^2 OOD-HR + 32 NATIVE 1024^2 STILLS)
# ==============================================================================
@torch.no_grad()
def task_core_2d(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n================ [TASK 1] CORE 2D MATRICES + 32 NATIVE 1024^2 STILLS ================", flush=True)
    res: Dict = {"id_512_6x6": {}, "ood_1024_6x6": {}, "curated_32_native_1024": {}, "latency_ms_1024": {}}
    v2d = [v for v in ["flux1", "sdxl", "sd21", "dcae32", "wan21", "wan22"] if v in rt.plugins]
    rt.attach_only(v2d, for_3d=False)

    for split_key, split_name in [("id_512_6x6", "val"), ("ood_1024_6x6", "ood")]:
        c2 = _load_p1_2d_v3(v2d, split=split_name, load_pixels=True)
        if smoke:
            c2 = {k: v[:2] for k, v in c2.items()}
        gt = c2["pixels"].float()
        # Ensure every VAE's latent cache matches `gt` resolution (e.g. val 512^2 has no pre-cached val_wan21_512.pt!)
        for v in v2d:
            expected_h = gt.shape[-2] // VAE_SPECS_3D[v].spatial_stride
            if c2[v].shape[0] != gt.shape[0] or c2[v].shape[-2] != expected_h:
                ad_c = rt.attached_vaes.get("__anchor_wan21__") if v == "wan21" else rt.attached_vaes.get(v)
                ad_e = ad_c if ad_c is not None else (load_3d_vae_decoder(v, device=rt.device, dtype=torch.bfloat16) if v in ("wan21", "wan22") else load_vae_decoder_for_eval(v, device=rt.device, dtype=torch.bfloat16))
                c2[v] = torch.cat([ad_e.encode_raw(gt[i : i + 1].unsqueeze(2).to(rt.device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(gt.shape[0])], dim=0)
                if ad_c is None:
                    del ad_e
                clear_npu()
        pairs = [(s, t) for s in v2d for t in v2d if s != t]
        if smoke:
            pairs = [(s, t) for s, t in [("flux1", "sdxl"), ("dcae32", "flux1"), ("sd21", "flux1"), ("flux1", "wan21"), ("flux1", "wan22"), ("flux1", "dcae32")] if s in v2d and t in v2d]

        for tgt in sorted(set(t for _, t in pairs)):
            ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else rt.attached_vaes.get(tgt)
            ad = ad_c if ad_c is not None else (load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16) if tgt in ("wan21", "wan22") else load_vae_decoder_for_eval(tgt, device=rt.device, dtype=torch.bfloat16))
            ora = decode_latents_batched(ad, c2[tgt], batch_size=1) if (split_name == "val" or tgt == "wan21" or smoke) else get_or_cache_2d_oracle(tgt, c2[tgt], device=rt.device)
            for src, _ in [p for p in pairs if p[1] == tgt]:
                preds, lats = [], []
                for i in range(c2[src].shape[0]):
                    zt, ms = rt.translate(src, tgt, c2[src][i : i + 1], t_phys=1, timed=(split_name == "ood"))
                    preds.append(zt.float().cpu())
                    if i > 0 or smoke:
                        lats.append(ms)
                rec = decode_latents_batched(ad, torch.cat(preds, dim=0), batch_size=1)
                m_gt = compute_img_metrics_dual(rec, gt, lp_alex, lp_vgg, rt.device)
                m_or = compute_img_metrics_dual(rec, ora, lp_alex, lp_vgg, rt.device)
                res[split_key][f"{src}->{tgt}"] = {"vs_gt": m_gt, "vs_oracle": m_or}
                if split_name == "ood":
                    res["latency_ms_1024"][f"{src}->{tgt}"] = round(float(np.mean(lats)), 2) if lats else 0.0
                print(
                    f"  [2D-{split_name:3s}] {src:7s}->{tgt:7s} | GT: {m_gt['psnr']:.2f}/SS {m_gt['ssim']:.4f}/LP {m_gt['lpips']:.4f}(v {m_gt['lpips_vgg']:.4f}) | "
                    f"Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f}",
                    flush=True,
                )
            if ad_c is None:
                del ad
            del ora
            clear_npu()

    # ---- Curated Bright Native 1024^2 Stills (Table 11 parity: 32 Unsplash if mounted, else all 16 curated_v8/media/images!) ----
    c32_path = CL_ROOT / "curated_v8" / "curated_2d_32.json"
    items32 = []
    if c32_path.exists():
        meta32 = json.loads(c32_path.read_text())
        items32 = [it for cat_list in meta32.values() for it in cat_list if Path(it["path"]).exists()]
    if not items32 and (CURATED_DIR / "images").exists():
        items32 = [{"id": p.stem, "path": str(p)} for p in sorted((CURATED_DIR / "images").glob("*.jpg"))]
    if smoke:
        items32 = items32[:2]
    if items32:
            print(f"  [2D-Curated32] Evaluating {len(items32)} native 1024^2 stills...", flush=True)
            imgs32 = torch.cat([load_curated_image(Path(it["path"]), (1024, 1024)) for it in items32], dim=0)
            c32_vaes = [v for v in ["flux1", "sdxl", "sd21", "dcae32", "wan21", "wan22"] if v in rt.plugins]
            z32: Dict[str, torch.Tensor] = {}
            ora32: Dict[str, torch.Tensor] = {}
            for v in c32_vaes:
                ad_c = rt.attached_vaes.get("__anchor_wan21__") if v == "wan21" else rt.attached_vaes.get(v)
                ad = ad_c if ad_c is not None else (load_3d_vae_decoder(v, device=rt.device, dtype=torch.bfloat16) if v in ("wan21", "wan22") else load_vae_decoder_for_eval(v, device=rt.device, dtype=torch.bfloat16))
                zs = [ad.encode_raw(imgs32[i : i + 1].unsqueeze(2).to(rt.device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for i in range(len(items32))]
                z32[v] = torch.cat(zs, dim=0)
                ora32[v] = decode_latents_batched(ad, z32[v], batch_size=1)
                if ad_c is None:
                    del ad
                clear_npu()

            c32_routes = [
                ("flux1", "sdxl"), ("dcae32", "flux1"), ("sd21", "flux1"),
                ("flux1", "wan22"), ("flux1", "wan21"), ("dcae32", "wan21"),
                ("sdxl", "flux1"), ("flux1", "sd21"),
            ]
            c32_routes = [(s, t) for s, t in c32_routes if s in z32 and t in z32]
            vis_dir = out_dir / "parity_2d_32"
            vis_dir.mkdir(parents=True, exist_ok=True)

            for tgt in sorted(set(t for _, t in c32_routes)):
                ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else rt.attached_vaes.get(tgt)
                ad = ad_c if ad_c is not None else (load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16) if tgt in ("wan21", "wan22") else load_vae_decoder_for_eval(tgt, device=rt.device, dtype=torch.bfloat16))
                for src, _ in [p for p in c32_routes if p[1] == tgt]:
                    preds = [rt.translate(src, tgt, z32[src][i : i + 1], t_phys=1)[0].float().cpu() for i in range(len(items32))]
                    rec = decode_latents_batched(ad, torch.cat(preds, dim=0), batch_size=1)
                    m_gt = compute_img_metrics_dual(rec, imgs32, lp_alex, lp_vgg, rt.device)
                    m_or = compute_img_metrics_dual(rec, ora32[tgt], lp_alex, lp_vgg, rt.device)
                    dy_dx = float(((rec[:, :, 1:, :] - rec[:, :, :-1, :]).abs().mean() / ((rec[:, :, :, 1:] - rec[:, :, :, :-1]).abs().mean() + 1e-6)).item())
                    g_dicts = [_fft_grid_peaks_2d(rec[i]) for i in range(min(8, len(items32)))]
                    grid_pk = float(np.mean([max(d.values()) if isinstance(d, dict) and d else 0.0 for d in g_dicts]))
                    grid_8px = float(np.mean([d.get("grid_8px_x", 0.0) if isinstance(d, dict) else 0.0 for d in g_dicts]))
                    res["curated_32_native_1024"][f"{src}->{tgt}"] = {
                        "n_images": len(items32),
                        "vs_gt": m_gt,
                        "vs_oracle": m_or,
                        "dy_over_dx": round(dy_dx, 3),
                        "grid_peak_mean": round(grid_pk, 3),
                        "grid_8px_mean": round(grid_8px, 3),
                    }
                    print(
                        f"  [Curated32] {src:7s}->{tgt:7s} | GT: {m_gt['psnr']:.2f}/SS {m_gt['ssim']:.4f}/LP {m_gt['lpips']:.4f}(v {m_gt['lpips_vgg']:.4f}) | "
                        f"Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f} | dy/dx={dy_dx:.2f}",
                        flush=True,
                    )
                    if (src, tgt) in (("flux1", "sdxl"), ("dcae32", "flux1"), ("sd21", "flux1")):
                        save_annotated_strip(
                            [("GT 1024^2", imgs32[0]), (f"v8 {src}->{tgt} ({m_gt['psnr']:.2f}dB/LP {m_gt['lpips']:.3f})", rec[0]), (f"{tgt} Oracle", ora32[tgt][0])],
                            vis_dir / f"cur32_{src}_to_{tgt}_img0.jpg",
                            banner=f"UniLatent-FM v8 Native 1024^2 (32-still benchmark) | {src}->{tgt}",
                            panel_w=520,
                        )
                if ad_c is None:
                    del ad
                clear_npu()

    rt.detach_all_grafts()
    atomic_json_write(res, out_dir / "parity_core_2d.json")
    return res


# ==============================================================================
# TASK 2: CORE 3D MATRICES (480p OOD-HR 9-VAE + 65f OOD-LONG + INSAVE-4)
# ==============================================================================
@torch.no_grad()
def task_core_3d(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n================ [TASK 2] CORE 3D MATRICES (480p 9-VAE + 65f LONG + INSAVE-4) ================", flush=True)
    res: Dict = {"ood_hr_480p_33f": {}, "ood_long_256p_65f": {}, "insave4_480p_33f": {}, "clip_audits": {}, "latency_ms_480p": {}}

    # ---- 2A: 480p OOD-HR (12 clips, 33f) across ALL 9 video VAEs ----
    bidir_3d = [v for v in ["wan21", "wan22", "hunyuan", "cogvideox", "minimax_h3", "ltx23", "ltx2", "ltx_video"] if v in rt.plugins]
    all_3d = bidir_3d + ([v for v in ["mochi1"] if v in rt.plugins])
    c_hr = load_video_cache(all_3d, split="ood_hr", load_pixels=True)
    if smoke:
        c_hr = {k: v[:1] for k, v in c_hr.items()}
    gt_hr = c_hr["pixels"].float()

    # Full 8x8 bidirectional + mochi1->8 = 64 directed routes!
    pairs_hr = [(s, t) for s in all_3d for t in bidir_3d if s != t]
    if smoke:
        pairs_hr = [(s, t) for s, t in [("minimax_h3", "wan21"), ("minimax_h3", "wan22"), ("minimax_h3", "hunyuan"), ("wan21", "minimax_h3"), ("wan21", "ltx23"), ("ltx23", "wan21"), ("mochi1", "wan21")] if s in all_3d and t in bidir_3d]

    for tgt in sorted(set(t for _, t in pairs_hr)):
        ora_hr = get_or_cache_video_oracle(tgt, "ood_hr", c_hr[tgt], t_phys=33, device=rt.device) if not smoke else None
        for src, _ in [p for p in pairs_hr if p[1] == tgt]:
            rt.attach_only([src, tgt], for_3d=True)
            preds, lats = [], []
            for i in range(c_hr[src].shape[0]):
                zt, ms = rt.translate(src, tgt, c_hr[src][i : i + 1], t_phys=33, timed=True)
                preds.append(zt.float().cpu())
                if i > 0 or smoke:
                    lats.append(ms)
            # Load full untrimmed decoder for tgt (NEVER reuse trimmed K=18 H3!)
            ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else (None if tgt == "minimax_h3" else rt.attached_vaes.get(tgt))
            ad_t = ad_c if ad_c is not None else load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
            if ora_hr is None:
                ora_hr = rt.run_lowmem_decode(ad_t, lambda: decode_video_latents_bs1(ad_t, c_hr[tgt].float(), t_phys=33))
            rec = rt.run_lowmem_decode(ad_t, lambda: decode_video_latents_bs1(ad_t, torch.cat(preds, dim=0), t_phys=33))
            if ad_c is None:
                del ad_t
            m_gt = compute_vid_metrics_dual(rec, gt_hr, lp_alex, lp_vgg)
            m_or = compute_vid_metrics_dual(rec, ora_hr, lp_alex, lp_vgg)
            res["ood_hr_480p_33f"][f"{src}->{tgt}"] = {"vs_gt": m_gt, "vs_oracle": m_or}
            res["latency_ms_480p"][f"{src}->{tgt}"] = round(float(np.mean(lats)), 2) if lats else 0.0

            # LatentPrism Table 6 & 7 specialized clip audits:
            if (src, tgt) == ("wan21", "ltx23") and rec.shape[0] > 5:
                m5 = compute_vid_metrics_dual(rec[5:6], gt_hr[5:6], lp_alex, None)
                m5_or = compute_vid_metrics_dual(rec[5:6], ora_hr[5:6], lp_alex, None)
                res["clip_audits"]["clip05_fast_motion_wan21_to_ltx23"] = {"vs_gt": m5, "vs_oracle": m5_or}
            if (src, tgt) == ("ltx23", "wan21") and rec.shape[0] > 0:
                pf_ps = []
                for f in range(rec.shape[2]):
                    mse = float(((rec[0, :, f] - gt_hr[0, :, f]) ** 2).mean().item())
                    pf_ps.append(10.0 * np.log10(4.0 / max(mse, 1e-10)))
                even_ps = float(np.mean([pf_ps[f] for f in range(0, len(pf_ps), 2)]))
                odd_ps = float(np.mean([pf_ps[f] for f in range(1, len(pf_ps), 2)]))
                res["clip_audits"]["clip00_oddeven_ltx23_to_wan21"] = {
                    "even_psnr": round(even_ps, 2),
                    "odd_psnr": round(odd_ps, 2),
                    "odd_even_gap_db": round(even_ps - odd_ps, 3),
                }
            if (src, tgt) == ("minimax_h3", "wan22") and rec.shape[0] > 0:
                pf_ps_or = []
                for f in range(rec.shape[2]):
                    mse = float(((rec[0, :, f] - ora_hr[0, :, f]) ** 2).mean().item())
                    pf_ps_or.append(10.0 * np.log10(4.0 / max(mse, 1e-10)))
                res["clip_audits"]["h3_to_wan22_f00_f01_f02_psnr_vs_ora"] = [round(x, 2) for x in pf_ps_or[:5]]

            print(
                f"  [3D-480p] {src:10s}->{tgt:10s} | GT: {m_gt['psnr']:.2f}/SS {m_gt['ssim']:.4f}/tP {m_gt['tpsnr']:.2f}/LP {m_gt['lpips']:.4f}(v {m_gt['lpips_vgg']:.4f}) | "
                f"Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f} | {res['latency_ms_480p'][f'{src}->{tgt}']:.1f}ms",
                flush=True,
            )
            rt.detach_all_grafts()
        del ora_hr
        clear_npu()

    # ---- 2B: 65f OOD-Long (12 clips, 65f, 256x256) ----
    c_lg = load_video_cache(all_3d, split="ood_long", load_pixels=True)
    if smoke:
        c_lg = {k: v[:1] for k, v in c_lg.items()}
    gt_lg = c_lg["pixels"].float()
    pairs_lg = [
        ("minimax_h3", "wan21"), ("wan21", "minimax_h3"),
        ("minimax_h3", "wan22"), ("minimax_h3", "hunyuan"),
        ("wan22", "wan21"), ("wan21", "wan22"),
        ("hunyuan", "wan21"), ("wan21", "hunyuan"),
        ("cogvideox", "wan21"), ("wan21", "cogvideox"),
        ("ltx23", "wan21"), ("wan21", "ltx23"),
        ("ltx2", "wan21"), ("ltx_video", "wan21"), ("mochi1", "wan21"),
    ]
    pairs_lg = [(s, t) for s, t in pairs_lg if s in all_3d and t in bidir_3d]
    if smoke:
        pairs_lg = pairs_lg[:4]

    for tgt in sorted(set(t for _, t in pairs_lg)):
        ora_lg = get_or_cache_video_oracle(tgt, "ood_long", c_lg[tgt], t_phys=65, device=rt.device) if not smoke else None
        for src, _ in [p for p in pairs_lg if p[1] == tgt]:
            rt.attach_only([src, tgt], for_3d=True)
            preds = [rt.translate(src, tgt, c_lg[src][i : i + 1], t_phys=65)[0].float().cpu() for i in range(c_lg[src].shape[0])]
            ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else (None if tgt == "minimax_h3" else rt.attached_vaes.get(tgt))
            ad_t = ad_c if ad_c is not None else load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
            if ora_lg is None:
                ora_lg = rt.run_lowmem_decode(ad_t, lambda: decode_video_latents_bs1(ad_t, c_lg[tgt].float(), t_phys=65))
            rec = rt.run_lowmem_decode(ad_t, lambda: decode_video_latents_bs1(ad_t, torch.cat(preds, dim=0), t_phys=65))
            if ad_c is None:
                del ad_t
            m_gt = compute_vid_metrics_dual(rec, gt_lg, lp_alex, lp_vgg)
            m_or = compute_vid_metrics_dual(rec, ora_lg, lp_alex, lp_vgg)
            res["ood_long_256p_65f"][f"{src}->{tgt}"] = {"vs_gt": m_gt, "vs_oracle": m_or}
            print(f"  [3D-65f ] {src:10s}->{tgt:10s} | GT: {m_gt['psnr']:.2f}/SS {m_gt['ssim']:.4f}/tP {m_gt['tpsnr']:.2f}/LP {m_gt['lpips']:.4f} | Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f}", flush=True)
            rt.detach_all_grafts()
        del ora_lg
        clear_npu()

    # ---- 2C: InsAVE-4 Bright Daylight Benchmark (480x832x33f) ----
    ins_ids = ["00024", "00052", "00208", "00256"]
    ins_paths = [(cid, INSAVE_DIR / f"{cid}_original.mp4") for cid in ins_ids if (INSAVE_DIR / f"{cid}_original.mp4").exists()]
    if smoke:
        ins_paths = ins_paths[:1]
    if ins_paths:
        print(f"  [InsAVE-4] Evaluating {len(ins_paths)} bright daylight 480p clips...", flush=True)
        ins_vids49 = {cid: load_curated_video(p, 49, (480, 832)) for cid, p in ins_paths}
        ins_vids33 = {cid: v[:, :, :33] for cid, v in ins_vids49.items()}
        ins_routes = [
            ("wan21", "ltx23"), ("ltx23", "wan21"),
            ("minimax_h3", "wan21"), ("minimax_h3", "wan22"), ("minimax_h3", "hunyuan"),
            ("wan22", "wan21"), ("hunyuan", "wan21"),
        ]
        ins_routes = [(s, t) for s, t in ins_routes if s in rt.plugins and t in rt.plugins]
        if smoke:
            ins_routes = ins_routes[:2]
        ins_vaes = sorted(set([s for s, _ in ins_routes] + [t for _, t in ins_routes]))
        z_ins: Dict[str, Dict[str, torch.Tensor]] = {v: {} for v in ins_vaes}
        ora_ins: Dict[str, Dict[str, torch.Tensor]] = {}
        tgt_ins = set(t for _, t in ins_routes)
        for v in ins_vaes:
            ad = load_3d_vae_decoder(v, device=rt.device, dtype=torch.bfloat16)
            for cid, _ in ins_paths:
                xin = ins_vids49[cid] if v == "minimax_h3" else ins_vids33[cid]
                z_ins[v][cid] = ad.encode_raw(xin.to(rt.device, dtype=torch.bfloat16)).float().cpu()
            if v in tgt_ins:
                ora_ins[v] = {cid: decode_video_latents_bs1(ad, z_ins[v][cid], t_phys=33) for cid, _ in ins_paths}
            del ad
            clear_npu()

        ins_dir = out_dir / "parity_insave4"
        ins_dir.mkdir(parents=True, exist_ok=True)
        for src, tgt in ins_routes:
            rt.attach_only([src, tgt], for_3d=True)
            z_preds = {cid: rt.translate(src, tgt, z_ins[src][cid], t_phys=33)[0].float().cpu() for cid, _ in ins_paths}
            ad_c = rt.attached_vaes.get("__anchor_wan21__") if tgt == "wan21" else (None if tgt == "minimax_h3" else rt.attached_vaes.get(tgt))
            ad_t = ad_c if ad_c is not None else load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
            recs = rt.run_lowmem_decode(ad_t, lambda: {cid: decode_video_latents_bs1(ad_t, z_preds[cid], t_phys=33) for cid, _ in ins_paths})
            if ad_c is None:
                del ad_t
            pred_cat = torch.cat([recs[cid] for cid, _ in ins_paths], dim=0)
            gt_cat = torch.cat([ins_vids33[cid] for cid, _ in ins_paths], dim=0)
            ora_cat = torch.cat([ora_ins[tgt][cid] for cid, _ in ins_paths], dim=0)
            m_gt = compute_vid_metrics_dual(pred_cat, gt_cat, lp_alex, lp_vgg)
            m_or = compute_vid_metrics_dual(pred_cat, ora_cat, lp_alex, lp_vgg)
            res["insave4_480p_33f"][f"{src}->{tgt}"] = {"vs_gt": m_gt, "vs_oracle": m_or}
            print(f"  [InsAVE-4] {src:10s}->{tgt:10s} | GT: {m_gt['psnr']:.2f}/SS {m_gt['ssim']:.4f}/LP {m_gt['lpips']:.4f} | Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f}", flush=True)
            cid0 = ins_paths[0][0]
            save_annotated_strip(
                [("GT InsAVE", ins_vids33[cid0][0, :, 16]), (f"v8 {src}->{tgt} ({m_gt['psnr']:.2f}dB/LP {m_gt['lpips']:.3f})", recs[cid0][0, :, 16]), (f"{tgt} Oracle", ora_ins[tgt][cid0][0, :, 16])],
                ins_dir / f"insave_{cid0}_{src}_to_{tgt}_f16.jpg",
                banner=f"UniLatent-FM v8 InsAVE-4 Bright Daylight | {src}->{tgt}",
                panel_w=520,
            )
            rt.detach_all_grafts()

    atomic_json_write(res, out_dir / "parity_core_3d.json")
    return res


# ==============================================================================
# TASK 3: ISOLATED RESOURCE ACCOUNTING (HBM, PARAMS, 0.0ms LoRA, LATENCY VS PIXELRT)
# ==============================================================================
@torch.no_grad()
def task_resources(rt: V8Runtime, out_dir: Path, smoke: bool) -> Dict:
    print("\n================ [TASK 3] ISOLATED 910B3 RESOURCE & LATENCY ACCOUNTING ================", flush=True)
    bb_m = round(sum(p.numel() for p in rt.backbone.parameters()) / 1e6, 2)
    plugin_params = {v: pl.param_breakdown() for v, pl in sorted(rt.plugins.items())}
    res: Dict = {
        "backbone_frozen_params_m": bb_m,
        "lora_merge_verify": rt.merge_check,
        "plugin_params_m": plugin_params,
        "routes_2d_1024": {},
        "routes_3d_480p_33f": {},
    }

    # 2D 1024^2 latency + isolated peak HBM + PixelRT comparison
    c2 = _load_p1_2d_v3([v for v in ["flux1", "sdxl", "dcae32", "wan21", "wan22"] if v in rt.plugins], split="ood", load_pixels=False)
    routes_2d = [("flux1", "wan21"), ("flux1", "sdxl"), ("dcae32", "flux1"), ("flux1", "wan22")]
    routes_2d = [(s, t) for s, t in routes_2d if s in c2 and t in c2]
    if smoke:
        routes_2d = routes_2d[:2]
    n_runs = 2 if smoke else 5
    for src, tgt in routes_2d:
        rt.attach_only([src, tgt], for_3d=False)
        clear_npu()
        torch.npu.reset_peak_memory_stats(rt.device)
        z0 = c2[src][:1]
        lats = []
        for k in range(n_runs):
            _, ms = rt.translate(src, tgt, z0, t_phys=1, timed=True)
            if k > 0 or smoke:
                lats.append(ms)
        peak_gb = round(float(torch.npu.max_memory_allocated(rt.device)) / (1024 ** 3), 2)
        rt.detach_all_grafts()

        # PixelRT timing (D_src + E_tgt)
        ad_s = load_3d_vae_decoder(src, device=rt.device, dtype=torch.bfloat16) if src in ("wan21", "wan22") else load_vae_decoder_for_eval(src, device=rt.device, dtype=torch.bfloat16)
        ad_t = load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16) if tgt in ("wan21", "wan22") else load_vae_decoder_for_eval(tgt, device=rt.device, dtype=torch.bfloat16)
        prt_lats = []
        z0_d = z0.unsqueeze(2).to(rt.device, dtype=torch.bfloat16)
        for k in range(n_runs):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            x = ad_s.decode_raw(z0_d).clamp(-1.0, 1.0)
            _ = ad_t.encode_raw(x)
            torch.npu.synchronize()
            if k > 0 or smoke:
                prt_lats.append((time.perf_counter() - t0) * 1000.0)
        del ad_s, ad_t
        clear_npu()
        b_ms, p_ms = round(float(np.median(lats)), 2), round(float(np.median(prt_lats)), 2)
        res["routes_2d_1024"][f"{src}->{tgt}"] = {
            "bridge_ms": b_ms,
            "pixelrt_ms": p_ms,
            "speedup_x": round(p_ms / max(b_ms, 1e-3), 2),
            "peak_hbm_gb": peak_gb,
        }
        print(f"  [Res-2D] {src:7s}->{tgt:7s} | bridge={b_ms:.1f}ms vs PixelRT={p_ms:.1f}ms ({p_ms/max(b_ms,1e-3):.2f}x) | peakHBM={peak_gb:.2f}GB", flush=True)

    # 3D 480p x 33f latency + isolated peak HBM + PixelRT comparison
    c3 = load_video_cache([v for v in ["minimax_h3", "wan21", "wan22", "hunyuan", "ltx23"] if v in rt.plugins], split="ood_hr", load_pixels=False)
    routes_3d = [("minimax_h3", "wan21"), ("minimax_h3", "wan22"), ("minimax_h3", "hunyuan"), ("wan21", "ltx23"), ("ltx23", "wan21")]
    routes_3d = [(s, t) for s, t in routes_3d if s in c3 and t in c3]
    if smoke:
        routes_3d = routes_3d[:2]
    for src, tgt in routes_3d:
        rt.attach_only([src, tgt], for_3d=True)
        clear_npu()
        torch.npu.reset_peak_memory_stats(rt.device)
        z0 = c3[src][:1]
        lats = []
        for k in range(2 if smoke else 4):
            _, ms = rt.translate(src, tgt, z0, t_phys=33, timed=True)
            if k > 0 or smoke:
                lats.append(ms)
        peak_gb = round(float(torch.npu.max_memory_allocated(rt.device)) / (1024 ** 3), 2)
        rt.detach_all_grafts()

        ad_s = load_3d_vae_decoder(src, device=rt.device, dtype=torch.bfloat16)
        ad_t = load_3d_vae_decoder(tgt, device=rt.device, dtype=torch.bfloat16)
        prt_lats = []
        z0_d = z0.to(rt.device, dtype=torch.bfloat16)
        for k in range(2 if smoke else 3):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            x = ad_s.decode_raw(z0_d).clamp(-1.0, 1.0)[:, :, :33]
            _ = ad_t.encode_raw(x)
            torch.npu.synchronize()
            if k > 0 or smoke:
                prt_lats.append((time.perf_counter() - t0) * 1000.0)
        del ad_s, ad_t
        clear_npu()
        b_ms, p_ms = round(float(np.median(lats)), 1), round(float(np.median(prt_lats)), 1)
        res["routes_3d_480p_33f"][f"{src}->{tgt}"] = {
            "bridge_ms": b_ms,
            "pixelrt_ms": p_ms,
            "speedup_x": round(p_ms / max(b_ms, 1e-3), 2),
            "peak_hbm_gb": peak_gb,
        }
        print(f"  [Res-3D] {src:10s}->{tgt:10s} | bridge={b_ms:.1f}ms vs PixelRT={p_ms:.1f}ms ({p_ms/max(b_ms,1e-3):.2f}x) | peakHBM={peak_gb:.2f}GB", flush=True)

    atomic_json_write(res, out_dir / "parity_resources.json")
    return res


# ==============================================================================
# TASK 4: APP 1 (23MB EDGE FLASHDECODER) + APP 2 (ULTRAFLASH 1K VIDEO SR [Enc]+[Gen])
# ==============================================================================
@torch.no_grad()
def task_flash_sr(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n================ [TASK 4] APP 1 (FLASHDECODER 23MB) + APP 2 (ULTRAFLASH 1K SR [Enc]+[Gen]) ================", flush=True)
    from cross_latent.adapters import load_vae_adapter
    from phase1b_part1_real_sr import (
        WEIGHTS_PIPE,
        FlashDecoder,
        WanVAE,
        build_ultraflash_1k,
        run_ultraflash_1k_from_wan_norm,
    )

    res: Dict = {"app1_flash_decoder_480p": {}, "app2_ultraflash_1k_enc": {}, "app2_ultraflash_1k_gen_h3": {}}
    src_vaes = [v for v in ["minimax_h3", "hunyuan", "wan22", "cogvideox", "ltx23", "mochi1"] if v in rt.plugins]
    if smoke:
        src_vaes = src_vaes[:2]
    c_hr = load_video_cache(sorted(set(src_vaes + ["wan21"])), split="ood_hr", load_pixels=True)
    if smoke:
        c_hr = {k: v[:1] for k, v in c_hr.items()}
    gt_hr = c_hr["pixels"].float()

    # Pre-translate all source VAEs -> Wan2.1 raw latents (so we can offload UniLatent cleanly before loading UltraFlash 1K!)
    z_wan_preds: Dict[str, torch.Tensor] = {}
    br_ms_map: Dict[str, float] = {}
    for src in src_vaes:
        rt.attach_only([src, "wan21"], for_3d=True)
        zs_out, lats = [], []
        for i in range(c_hr[src].shape[0]):
            zw, ms = rt.translate(src, "wan21", c_hr[src][i : i + 1], t_phys=33, timed=True)
            zs_out.append(zw.float().cpu())
            if i > 0 or smoke:
                lats.append(ms)
        z_wan_preds[src] = torch.cat(zs_out, dim=0)
        br_ms_map[src] = round(float(np.median(lats)), 1) if lats else 0.0
        rt.detach_all_grafts()

    # Also pre-translate genuine 28-step H3 DiT [Gen] latents -> Wan2.1 raw latents!
    rd_h3_p = CL_ROOT / "data_cache_v5_vid_realdit" / "realdit_384_h3_s0.pt"
    rd_rt_p = CL_ROOT / "data_cache_v5_vid_realdit" / "realdit_384_wan21_rt_s0.pt"
    z_gen_ours = z_gen_rt = None
    if rd_h3_p.exists() and rd_rt_p.exists() and "minimax_h3" in rt.plugins:
        n_gen = 1 if smoke else 6
        z_h3_gen = torch.load(rd_h3_p, map_location="cpu", weights_only=True)[:n_gen].float()
        z_gen_rt = torch.load(rd_rt_p, map_location="cpu", weights_only=True)[:n_gen].float()
        rt.attach_only(["minimax_h3", "wan21"], for_3d=True)
        z_gen_ours = torch.cat([rt.translate("minimax_h3", "wan21", z_h3_gen[i : i + 1], t_phys=33)[0].float().cpu() for i in range(n_gen)], dim=0)
        rt.detach_all_grafts()

    # Offload UniLatent to CPU while running FlashDecoder & UltraFlash 1K!
    rt.offload_to_cpu()

    # ---- App 1: 23MB FlashDecoder Hot-Swap ----
    vis_fl = out_dir / "app1_flash_480p"
    vis_fl.mkdir(parents=True, exist_ok=True)
    wan_vae = WanVAE(vae_pth=str(WEIGHTS_PIPE / "Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"), dtype=torch.bfloat16, device=rt.device)
    wan_vae.model.eval().requires_grad_(False)
    wan_ad = load_vae_adapter("wan21", device=rt.device, dtype=torch.bfloat16)
    wan_mean = torch.tensor(wan_ad.model.config.latents_mean, dtype=torch.float32, device=rt.device).view(1, 16, 1, 1, 1)
    wan_std = torch.tensor(wan_ad.model.config.latents_std, dtype=torch.float32, device=rt.device).view(1, 16, 1, 1, 1)

    flash_dec = FlashDecoder.__new__(FlashDecoder)
    FlashDecoder.__init__(flash_dec, wan_vae, segment=2, weights=WEIGHTS_PIPE / "Flash-VAED/Flash_VAED_Wan.pth")
    flash_dec = flash_dec.to(rt.device).eval().requires_grad_(False)
    flash_params_m = round(sum(p.numel() for p in flash_dec.parameters()) / 1e6, 2)

    def _decode_flash(z_raw_5d: torch.Tensor) -> Tuple[torch.Tensor, float]:
        torch.npu.synchronize()
        t0 = time.perf_counter()
        zn = ((z_raw_5d.to(rt.device).float() - wan_mean) / wan_std).to(torch.bfloat16)
        if zn.shape[2] % 2 == 1:
            zn = torch.cat([zn, zn[:, :, -1:]], dim=2)
        mem, chunks = None, []
        for off in range(0, zn.shape[2], 2):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                rgb, mem = flash_dec(zn[:, :, off : off + 2].float(), mem, first=(off == 0))
            chunks.append(rgb.float().cpu())
        torch.npu.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return torch.cat(chunks, dim=2)[:, :, :33].clamp(0.0, 1.0) * 2.0 - 1.0, ms

    ora_fl = torch.cat([_decode_flash(c_hr["wan21"][i : i + 1])[0] for i in range(gt_hr.shape[0])], dim=0)
    res["app1_flash_decoder_480p"]["flash_params_m"] = flash_params_m
    res["app1_flash_decoder_480p"]["wan21_flash_ceiling_vs_gt"] = compute_video_metrics(ora_fl, gt_hr, lp_alex)

    for src in src_vaes:
        recs, fl_ms = [], []
        for i in range(gt_hr.shape[0]):
            vf, ms = _decode_flash(z_wan_preds[src][i : i + 1])
            recs.append(vf)
            if i > 0 or smoke:
                fl_ms.append(ms)
        rec_all = torch.cat(recs, dim=0)
        m_gt = compute_video_metrics(rec_all, gt_hr, lp_alex)
        m_or = compute_video_metrics(rec_all, ora_fl, lp_alex)
        f_ms = round(float(np.median(fl_ms)), 1)
        tot_ms = round(br_ms_map[src] + f_ms, 1)
        res["app1_flash_decoder_480p"][f"{src}->U->FlashDec"] = {
            "vs_gt": m_gt,
            "vs_flash_oracle": m_or,
            "bridge_ms": br_ms_map[src],
            "flash_ms": f_ms,
            "total_ms": tot_ms,
        }
        print(f"  [App1:Flash] {src:10s}->FlashDec | GT: {m_gt['psnr']:.2f}/LP {m_gt['lpips']:.4f} | Ora: {m_or['psnr']:.2f}/LP {m_or['lpips']:.4f} | total={tot_ms}ms", flush=True)
        save_annotated_strip(
            [("GT 480p", gt_hr[0, :, 16]), (f"v8 {src}->Flash23MB ({m_gt['psnr']:.2f}dB)", rec_all[0, :, 16]), ("Wan2.1 Flash Oracle", ora_fl[0, :, 16])],
            vis_fl / f"app1_flash_{src}_f16.jpg",
            banner=f"App 1: 23MB Edge FlashDecoder Hot-Swap | {src}",
            panel_w=520,
        )

    # Native decoder timings for honest E2E speedup
    del flash_dec, wan_vae, wan_ad
    clear_npu()
    for src in src_vaes:
        ad_s = load_3d_vae_decoder(src, device=rt.device, dtype=torch.bfloat16)
        dec_m = round(sum(p.numel() for p in getattr(ad_s.model, "decoder", ad_s.model).parameters()) / 1e6, 2)
        nat_ms = []
        for i in range(min(3 if not smoke else 1, c_hr[src].shape[0])):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            _ = ad_s.decode_raw(c_hr[src][i : i + 1].to(rt.device, dtype=torch.bfloat16))
            torch.npu.synchronize()
            if i > 0 or smoke:
                nat_ms.append((time.perf_counter() - t0) * 1000.0)
        n_ms = round(float(np.median(nat_ms)), 1)
        ent = res["app1_flash_decoder_480p"][f"{src}->U->FlashDec"]
        ent["native_decode_ms"] = n_ms
        ent["native_dec_params_m"] = dec_m
        ent["e2e_speedup_x"] = round(n_ms / max(ent["total_ms"], 1e-3), 2)
        ent["dec_param_reduction_x"] = round(dec_m / max(flash_params_m, 1e-3), 1)
        del ad_s
        clear_npu()

    # ---- App 2: Frozen UltraFlash 1K Video SR ([Enc] + [Gen]) ----
    vis_sr = out_dir / "app2_ultraflash_1k"
    vis_sr.mkdir(parents=True, exist_ok=True)
    wan_vae_sr, up_sr, sr_net, flash_sr = build_ultraflash_1k(rt.device)
    wan_ad2 = load_vae_adapter("wan21", device=rt.device, dtype=torch.bfloat16)
    wm2 = torch.tensor(wan_ad2.model.config.latents_mean, dtype=torch.float32, device=rt.device).view(1, 16, 1, 1, 1)
    ws2 = torch.tensor(wan_ad2.model.config.latents_std, dtype=torch.float32, device=rt.device).view(1, 16, 1, 1, 1)
    del wan_ad2
    clear_npu()

    prompt_p = CL_ROOT / "runs/p1b/prompt_empty.pt"
    if not prompt_p.exists():
        prompt_p = WEIGHTS_PIPE / "prompt_empty.pt"
    if prompt_p.exists():
        prompt_emb = torch.load(prompt_p, map_location=rt.device, weights_only=False)
        if isinstance(prompt_emb, dict):
            prompt_emb = next(iter(prompt_emb.values()))
        prompt_emb = prompt_emb.to(device=rt.device, dtype=torch.bfloat16)
    else:
        prompt_emb = torch.zeros((1, 512, 4096), device=rt.device, dtype=torch.bfloat16)

    def _run_1k(z_wan_raw: torch.Tensor, seed: int) -> torch.Tensor:
        zn = ((z_wan_raw.to(rt.device).float() - wm2) / ws2).to(torch.bfloat16)
        out_vid, _ = run_ultraflash_1k_from_wan_norm(zn, up_sr, sr_net, flash_sr, prompt_emb, t_eval=33, seed=seed)
        return out_vid.float().cpu()

    enc_idxs = [0] if smoke else [i for i in [0, 1, 3, 5, 7, 9] if i < c_hr["wan21"].shape[0]]
    ora_1k = {i: _run_1k(c_hr["wan21"][i : i + 1], seed=101 + i) for i in enc_idxs}

    for src in src_vaes:
        ours_1k = {i: _run_1k(z_wan_preds[src][i : i + 1], seed=101 + i) for i in enc_idxs}
        p_cat = torch.cat([ours_1k[i] for i in enc_idxs], dim=0)
        o_cat = torch.cat([ora_1k[i] for i in enc_idxs], dim=0)
        m_or = compute_video_metrics(p_cat, o_cat, lp_alex)
        res["app2_ultraflash_1k_enc"][f"{src}->U->UltraFlash1K"] = {"n_clips": len(enc_idxs), "vs_wan21_1k_oracle": m_or}
        print(f"  [App2:1K-SR Enc] {src:10s}->1K SR | vs Wan2.1 1K Oracle: PSNR={m_or['psnr']:.2f} SS={m_or['ssim']:.4f} tP={m_or['tpsnr']:.2f} LP={m_or['lpips']:.4f}", flush=True)
        i0 = enc_idxs[0]
        save_annotated_strip(
            [(f"v8 {src}->UltraFlash 1K ({m_or['psnr']:.2f}dB/LP {m_or['lpips']:.3f})", ours_1k[i0][0, :, 16]), ("Wan2.1 Native 1K Oracle", ora_1k[i0][0, :, 16])],
            vis_sr / f"app2_1ksr_enc_{src}_clip{i0}_f16.jpg",
            banner=f"App 2: Frozen UltraFlash 1K Video SR [Enc] | {src}",
            panel_w=640,
        )
        save_side_by_side_mp4(
            [(f"v8 {src}->1K SR", ours_1k[i0]), ("Wan2.1 Native 1K Oracle", ora_1k[i0])],
            vis_sr / f"app2_1ksr_enc_{src}_clip{i0}.mp4",
            banner=f"UniLatent-FM v8 UltraFlash 1K Video SR [Enc] | {src}",
        )

    if z_gen_ours is not None and z_gen_rt is not None:
        n_gen = z_gen_ours.shape[0]
        g_ours = [_run_1k(z_gen_ours[i : i + 1], seed=301 + i) for i in range(n_gen)]
        g_rt = [_run_1k(z_gen_rt[i : i + 1], seed=301 + i) for i in range(n_gen)]
        m_gen = compute_video_metrics(torch.cat(g_ours, dim=0), torch.cat(g_rt, dim=0), lp_alex)
        res["app2_ultraflash_1k_gen_h3"] = {"n_clips": n_gen, "vs_pixelrt_1k": m_gen}
        print(f"  [App2:1K-SR Gen] H3-DiT[Gen]->1K SR | vs PixelRT 1K: PSNR={m_gen['psnr']:.2f} SS={m_gen['ssim']:.4f} tP={m_gen['tpsnr']:.2f} LP={m_gen['lpips']:.4f}", flush=True)
        save_annotated_strip(
            [(f"v8 H3[Gen]->UltraFlash 1K ({m_gen['psnr']:.2f}dB/LP {m_gen['lpips']:.3f})", g_ours[0][0, :, 16]), ("PixelRT H3[Gen]->1K", g_rt[0][0, :, 16])],
            vis_sr / "app2_1ksr_gen_h3_clip0_f16.jpg",
            banner="App 2: Genuine 28-Step MiniMax-H3 DiT [Gen] -> Frozen UltraFlash 1K SR",
            panel_w=640,
        )
        save_side_by_side_mp4(
            [("v8 H3[Gen]->1K SR", g_ours[0]), ("PixelRT H3[Gen]->1K", g_rt[0])],
            vis_sr / "app2_1ksr_gen_h3_clip0.mp4",
            banner="UniLatent-FM v8 Genuine H3 DiT [Gen] -> UltraFlash 1K SR",
        )

    del up_sr, sr_net, flash_sr, wan_vae_sr
    clear_npu()
    rt.reload_to_npu()
    atomic_json_write(res, out_dir / "parity_flash_sr.json")
    return res


# ==============================================================================
# TASK 5: APP 3 (FROZEN 5B WAN 2.2 TI2V-5B I2V 8x3=24 + V2V [Enc] 6x3=18 + [Gen] 8x2=16)
# ==============================================================================
@torch.no_grad()
def task_ti2v_5b(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n================ [TASK 5] APP 3: FROZEN 5B WAN 2.2 TI2V-5B (I2V 24 + V2V 18[Enc]+16[Gen]) ================", flush=True)
    from run_v66_wan22_ti2v_apps import (
        DEFAULT_NEG_PROMPT,
        load_wan22_ti2v_pipeline,
        run_wan22_i2v_from_latent,
        run_wan22_v2v_from_latent,
        wan22_raw_to_dit_norm,
    )

    res: Dict = {"app3a_flux_to_wan22_i2v_24": {}, "app3b_h3_to_wan22_v2v_enc_18": {}, "app3b_h3_to_wan22_v2v_gen_16": {}}
    vis_5b = out_dir / "app3_ti2v_5b"
    vis_5b.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: Pre-compute ALL FLUX->Wan2.2 & H3->Wan2.2 latents (Ours, PixelRT, Oracle) BEFORE loading 5B DiT! ----
    c2_ood = _load_p1_2d_v3(["flux1", "wan22"], split="ood", load_pixels=True)
    i2v_scenes = [
        (0, "scene00_drift", "Smooth cinematic camera pan, subtle natural atmospheric motion, crisp photographic details, film look."),
        (2, "scene02_breeze", "Gentle natural breeze, soft cinematic sunlight movement, crisp realistic textures, high definition video."),
        (4, "scene04_orbit", "Slow cinematic dolly push-in, vivid natural colors, crisp fine details, smooth realistic motion."),
        (6, "scene06_golden", "Warm sunlit cinematic motion, gentle ambient breeze, sharp textures, natural camera movement."),
        (8, "scene08_vivid", "Smooth tracking shot, vibrant crisp lighting, realistic subtle motion, cinematic 4K footage."),
        (10, "scene10_film", "Slow cinematic camera glide, natural depth and lighting, sharp fine details, smooth fluid motion."),
        (12, "scene12_clarity", "Gentle cinematic motion, crisp micro-textures, balanced natural film grading, steady smooth movement."),
        (14, "scene14_cinema", "Smooth slow-motion cinematic pan, crisp edges, rich natural colors, photorealistic video."),
    ]
    if smoke:
        i2v_scenes = i2v_scenes[:1]

    # Encode 480x832 first-frame images via FLUX.1 & Wan2.2 so shapes match TI2V-5B native 480x832!
    ad_fl = load_vae_decoder_for_eval("flux1", device=rt.device, dtype=torch.bfloat16)
    ad_w22 = load_3d_vae_decoder("wan22", device=rt.device, dtype=torch.bfloat16)
    i2v_pix: Dict[str, torch.Tensor] = {}
    z_fl_i2v: Dict[str, torch.Tensor] = {}
    z_w22_orc_i2v: Dict[str, torch.Tensor] = {}
    z_w22_rt_i2v: Dict[str, torch.Tensor] = {}
    for idx, tag, _ in i2v_scenes:
        im = F.interpolate(c2_ood["pixels"][idx : idx + 1].float(), size=(480, 832), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
        i2v_pix[tag] = im
        zf = ad_fl.encode_raw(im.unsqueeze(2).to(rt.device, dtype=torch.bfloat16))
        z_fl_i2v[tag] = zf[:, :, 0].float().cpu()
        x_fl = ad_fl.decode_raw(zf).clamp(-1.0, 1.0)
        z_w22_rt_i2v[tag] = ad_w22.encode_raw(x_fl).float().cpu()
        z_w22_orc_i2v[tag] = ad_w22.encode_raw(im.unsqueeze(2).to(rt.device, dtype=torch.bfloat16)).float().cpu()
    del ad_fl
    clear_npu()

    rt.attach_only(["flux1", "wan22"], for_3d=False)
    z_w22_ou_i2v: Dict[str, torch.Tensor] = {}
    i2v_cond_psnr, i2v_cond_lp = [], []
    for _, tag, _ in i2v_scenes:
        zw, _ = rt.translate("flux1", "wan22", z_fl_i2v[tag], t_phys=1)
        zw5 = zw.unsqueeze(2).float().cpu()
        z_w22_ou_i2v[tag] = zw5
        x_ou = ad_w22.decode_raw(zw5.to(rt.device, dtype=torch.bfloat16))[:, :, 0].float().cpu().clamp(-1.0, 1.0)
        m0 = compute_image_metrics(x_ou, i2v_pix[tag], lp_alex, rt.device, batch_size=1)
        i2v_cond_psnr.append(m0["psnr"])
        i2v_cond_lp.append(m0["lpips"])
    rt.detach_all_grafts()
    del ad_w22
    clear_npu()

    # Pre-compute H3->Wan2.2 [Enc] (6 clips @ 480x832) + [Gen] (8 genuine 28-step H3 DiT clips @ 384x640)
    c3_hr = load_video_cache(["minimax_h3", "wan22"], split="ood_hr", load_pixels=True)
    v2v_enc_cases = [
        (0, "clip00_cinematic", "Ultra-sharp cinematic film restoration, crisp fine textures, rich natural colors, smooth motion."),
        (2, "clip02_daylight", "Crisp high-definition daylight cinema footage, fine sharp details, natural realistic colors, smooth motion."),
        (4, "clip04_detail", "Cinematic 4K camera look, crisp micro-textures, balanced lighting, fluid natural motion."),
        (5, "clip05_golden", "Warm golden hour cinematic film look, crisp sunlit textures, refined detail and smooth motion."),
        (7, "clip07_twilight", "Cinematic twilight lighting with vivid crisp reflections, detailed filmic texture, smooth motion."),
        (9, "clip09_studio", "High-definition cinema footage, ultra-crisp micro-details, balanced studio grading, smooth motion."),
    ]
    if smoke:
        v2v_enc_cases = v2v_enc_cases[:1]

    rt.attach_only(["minimax_h3", "wan22"], for_3d=True)
    z_v2v_enc_ou, z_v2v_enc_orc, z_v2v_enc_rt = {}, {}, {}
    for idx, tag, _ in v2v_enc_cases:
        zw, _ = rt.translate("minimax_h3", "wan22", c3_hr["minimax_h3"][idx : idx + 1], t_phys=33)
        z_v2v_enc_ou[tag] = wan22_raw_to_dit_norm(zw.float().cpu())
        z_v2v_enc_orc[tag] = wan22_raw_to_dit_norm(c3_hr["wan22"][idx : idx + 1].float())

    # Genuine 28-step H3 [Gen] clips (384x640)
    rd_h3_p = CL_ROOT / "data_cache_v5_vid_realdit" / "realdit_384_h3_s0.pt"
    n_gen_v2v = 1 if smoke else 8
    z_v2v_gen_ou, z_v2v_gen_rt = [], []
    z_h3_gen = torch.load(rd_h3_p, map_location="cpu", weights_only=True)[:n_gen_v2v].float() if rd_h3_p.exists() else None
    if z_h3_gen is not None:
        for i in range(n_gen_v2v):
            zw, _ = rt.translate("minimax_h3", "wan22", z_h3_gen[i : i + 1], t_phys=33)
            z_v2v_gen_ou.append(wan22_raw_to_dit_norm(zw.float().cpu()))
    rt.offload_to_cpu()

    # Compute PixelRT H3->Wan2.2 latents for [Enc] and [Gen]
    ad_h3 = load_3d_vae_decoder("minimax_h3", device=rt.device, dtype=torch.bfloat16)
    ad_w22 = load_3d_vae_decoder("wan22", device=rt.device, dtype=torch.bfloat16)
    for idx, tag, _ in v2v_enc_cases:
        xh3 = ad_h3.decode_raw(c3_hr["minimax_h3"][idx : idx + 1].to(rt.device, dtype=torch.bfloat16)).clamp(-1.0, 1.0)[:, :, :33]
        z_v2v_enc_rt[tag] = wan22_raw_to_dit_norm(ad_w22.encode_raw(xh3).float().cpu())
    if z_h3_gen is not None:
        for i in range(n_gen_v2v):
            xh3 = ad_h3.decode_raw(z_h3_gen[i : i + 1].to(rt.device, dtype=torch.bfloat16)).clamp(-1.0, 1.0)[:, :, :33]
            z_v2v_gen_rt.append(wan22_raw_to_dit_norm(ad_w22.encode_raw(xh3).float().cpu()))
    del ad_h3, ad_w22
    clear_npu()

    # ---- Step 2: Load Frozen 5B Wan 2.2 TI2V-5B Pipeline ONCE and run ALL 24 + 18 + 16 = 58 rollouts! ----
    pipe = load_wan22_ti2v_pipeline(rt.device)
    all_prompts = list(set([p for _, _, p in i2v_scenes] + [p for _, _, p in v2v_enc_cases] + ["Ultra-sharp cinematic video refinement, crisp fine details, vivid natural colors, smooth motion."]))
    ctx_neg = pipe.prompter.encode_prompt(DEFAULT_NEG_PROMPT, positive=False, device=rt.device).cpu()
    ctx_map = {p: pipe.prompter.encode_prompt(p, positive=True, device=rt.device).cpu() for p in all_prompts}
    if pipe.text_encoder is not None:
        pipe.text_encoder.to("cpu")
        clear_npu()
    ctx_neg = ctx_neg.to(device=rt.device, dtype=torch.bfloat16)
    n_steps_i2v = 4 if smoke else 24
    n_steps_v2v = 4 if smoke else 20
    seeds_3 = [2027] if smoke else [2027, 3027, 4027]
    seeds_2 = [2027] if smoke else [2027, 3027]
    t_lat_run = 5 if smoke else 9

    # ---- 3A: 2D FLUX -> Wan 2.2 -> Frozen 5B TI2V-5B I2V (8x3=24 rollouts!) ----
    i2v_rt_m, i2v_or_m = [], []
    n_fail_i2v = 0
    for ci, (_, tag, prompt) in enumerate(i2v_scenes):
        ctx_pos = ctx_map[prompt].to(device=rt.device, dtype=torch.bfloat16)
        z_ou_n = wan22_raw_to_dit_norm(z_w22_ou_i2v[tag]).to(rt.device)
        z_rt_n = wan22_raw_to_dit_norm(z_w22_rt_i2v[tag]).to(rt.device)
        z_or_n = wan22_raw_to_dit_norm(z_w22_orc_i2v[tag]).to(rt.device)
        for sd in seeds_3:
            v_ou = run_wan22_i2v_from_latent(pipe, z_ou_n, ctx_pos, ctx_neg, num_frames=(17 if smoke else 33), num_steps=n_steps_i2v, cfg_scale=5.0, seed=sd + ci)
            v_rt = run_wan22_i2v_from_latent(pipe, z_rt_n, ctx_pos, ctx_neg, num_frames=(17 if smoke else 33), num_steps=n_steps_i2v, cfg_scale=5.0, seed=sd + ci)
            v_or = run_wan22_i2v_from_latent(pipe, z_or_n, ctx_pos, ctx_neg, num_frames=(17 if smoke else 33), num_steps=n_steps_i2v, cfg_scale=5.0, seed=sd + ci)
            m_rt = compute_video_metrics(v_ou, v_rt, lp_alex)
            m_or = compute_video_metrics(v_ou, v_or, lp_alex)
            i2v_rt_m.append(m_rt)
            i2v_or_m.append(m_or)
            if not np.isfinite(m_rt["psnr"]) or m_rt["psnr"] < 14.0:
                n_fail_i2v += 1
            if ci < 2 and sd == seeds_3[0]:
                save_side_by_side_mp4(
                    [("PixelRT FLUX->W22 + 5B I2V", v_rt), (f"v8 Zero-Decode + 5B I2V ({m_rt['psnr']:.1f}dB)", v_ou), ("Wan2.2 Oracle + 5B I2V", v_or)],
                    vis_5b / f"app3a_i2v_{tag}_s{sd}.mp4",
                    banner=f"UniLatent-FM v8 -> Frozen 5B Wan 2.2 TI2V-5B I2V | {tag}",
                )
    res["app3a_flux_to_wan22_i2v_24"] = {
        "n_rollouts": len(i2v_rt_m),
        "failures": n_fail_i2v,
        "f0_cond_vs_gt": {"psnr": round(float(np.mean(i2v_cond_psnr)), 2), "lpips": round(float(np.mean(i2v_cond_lp)), 4)},
        "vs_pixelrt": {k: round(float(np.mean([m[k] for m in i2v_rt_m])), 4 if k in ("ssim", "lpips") else 2) for k in ("psnr", "ssim", "tpsnr", "lpips")},
        "vs_oracle": {k: round(float(np.mean([m[k] for m in i2v_or_m])), 4 if k in ("ssim", "lpips") else 2) for k in ("psnr", "ssim", "tpsnr", "lpips")},
    }
    print(f"  [App3A:5B-I2V] {res['app3a_flux_to_wan22_i2v_24']}", flush=True)

    # ---- 3B [Enc]: 3D H3 -> Wan 2.2 -> Frozen 5B TI2V-5B V2V (6x3=18 rollouts!) ----
    v2v_rt_m, v2v_or_m = [], []
    for ci, (idx, tag, prompt) in enumerate(v2v_enc_cases):
        ctx_pos = ctx_map[prompt].to(device=rt.device, dtype=torch.bfloat16)
        for sd in seeds_3:
            v_ou = run_wan22_v2v_from_latent(pipe, z_v2v_enc_ou[tag][:, :, :t_lat_run].to(rt.device), ctx_pos, ctx_neg, denoising_strength=0.45, num_steps=n_steps_v2v, cfg_scale=5.0, seed=sd + ci)
            v_rt = run_wan22_v2v_from_latent(pipe, z_v2v_enc_rt[tag][:, :, :t_lat_run].to(rt.device), ctx_pos, ctx_neg, denoising_strength=0.45, num_steps=n_steps_v2v, cfg_scale=5.0, seed=sd + ci)
            v_or = run_wan22_v2v_from_latent(pipe, z_v2v_enc_orc[tag][:, :, :t_lat_run].to(rt.device), ctx_pos, ctx_neg, denoising_strength=0.45, num_steps=n_steps_v2v, cfg_scale=5.0, seed=sd + ci)
            m_rt = compute_video_metrics(v_ou, v_rt, lp_alex)
            m_or = compute_video_metrics(v_ou, v_or, lp_alex)
            v2v_rt_m.append(m_rt)
            v2v_or_m.append(m_or)
            if ci < 2 and sd == seeds_3[0]:
                save_side_by_side_mp4(
                    [("Input 480p GT", c3_hr["pixels"][idx : idx + 1, :, : v_ou.shape[2]].float()), ("PixelRT H3->W22 + 5B V2V", v_rt), (f"v8 Zero-Decode + 5B V2V ({m_rt['psnr']:.1f}dB)", v_ou)],
                    vis_5b / f"app3b_v2v_enc_{tag}_s{sd}.mp4",
                    banner=f"UniLatent-FM v8 H3->Wan2.2 -> Frozen 5B TI2V-5B V2V [Enc] | {tag}",
                )
    res["app3b_h3_to_wan22_v2v_enc_18"] = {
        "n_rollouts": len(v2v_rt_m),
        "vs_pixelrt": {k: round(float(np.mean([m[k] for m in v2v_rt_m])), 4 if k in ("ssim", "lpips") else 2) for k in ("psnr", "ssim", "tpsnr", "lpips")},
        "vs_oracle": {k: round(float(np.mean([m[k] for m in v2v_or_m])), 4 if k in ("ssim", "lpips") else 2) for k in ("psnr", "ssim", "tpsnr", "lpips")},
    }
    print(f"  [App3B:5B-V2V Enc] {res['app3b_h3_to_wan22_v2v_enc_18']}", flush=True)

    # ---- 3B [Gen]: Genuine 28-step H3 DiT [Gen] -> Wan 2.2 -> Frozen 5B TI2V-5B V2V (8x2=16 rollouts!) ----
    if z_v2v_gen_ou:
        gen_rt_m = []
        ctx_pos = ctx_map["Ultra-sharp cinematic video refinement, crisp fine details, vivid natural colors, smooth motion."].to(device=rt.device, dtype=torch.bfloat16)
        for ci in range(len(z_v2v_gen_ou)):
            for sd in seeds_2:
                v_ou = run_wan22_v2v_from_latent(pipe, z_v2v_gen_ou[ci][:, :, :t_lat_run].to(rt.device), ctx_pos, ctx_neg, denoising_strength=0.45, num_steps=n_steps_v2v, cfg_scale=5.0, seed=sd + 100 + ci)
                v_rt = run_wan22_v2v_from_latent(pipe, z_v2v_gen_rt[ci][:, :, :t_lat_run].to(rt.device), ctx_pos, ctx_neg, denoising_strength=0.45, num_steps=n_steps_v2v, cfg_scale=5.0, seed=sd + 100 + ci)
                m_rt = compute_video_metrics(v_ou, v_rt, lp_alex)
                gen_rt_m.append(m_rt)
                if ci < 2 and sd == seeds_2[0]:
                    save_side_by_side_mp4(
                        [("PixelRT H3[Gen]->W22 + 5B V2V", v_rt), (f"v8 Zero-Decode H3[Gen] + 5B V2V ({m_rt['psnr']:.1f}dB)", v_ou)],
                        vis_5b / f"app3b_v2v_gen_clip{ci}_s{sd}.mp4",
                        banner=f"UniLatent-FM v8 Genuine H3 DiT [Gen] -> 5B TI2V-5B V2V | clip{ci}",
                    )
        res["app3b_h3_to_wan22_v2v_gen_16"] = {
            "n_rollouts": len(gen_rt_m),
            "latent_r2_vs_pixelrt": round(float(np.mean([
                1.0 - float(((z_v2v_gen_ou[ci] - z_v2v_gen_rt[ci]) ** 2).mean().item())
                / max(float(((z_v2v_gen_rt[ci] - z_v2v_gen_rt[ci].mean()) ** 2).mean().item()), 1e-8)
                for ci in range(len(z_v2v_gen_ou))
            ])), 4),
            "vs_pixelrt": {k: round(float(np.mean([m[k] for m in gen_rt_m])), 4 if k in ("ssim", "lpips") else 2) for k in ("psnr", "ssim", "tpsnr", "lpips")},
        }
        print(f"  [App3B:5B-V2V Gen] {res['app3b_h3_to_wan22_v2v_gen_16']}", flush=True)

    del pipe
    clear_npu()
    rt.reload_to_npu()
    atomic_json_write(res, out_dir / "parity_ti2v_5b.json")
    return res


# ==============================================================================
# TASK 6: APP 4 (SDXL SDEDIT + INPAINT + 3D->2D V2V) + APP 5 (8x/4x COMP) + APP 6 (U-COMPOSITING)
# ==============================================================================
@torch.no_grad()
def task_edit_comp(rt: V8Runtime, out_dir: Path, lp_alex: lpips.LPIPS, smoke: bool) -> Dict:
    print("\n================ [TASK 6] APP 4 (SDEDIT/INPAINT/3D->2D) + APP 5 (8x/4x COMP) + APP 6 (U-COMP) ================", flush=True)
    res: Dict = {
        "app5_compression_8x_2d": {},
        "app5_compression_4x_3d": {},
        "app6_u_compositing": {},
        "app4a_sdxl_sdedit_1024": {},
        "app4b_sdxl_inpaint_1024": {},
        "app4c_3d_to_2d_v2v_sd21": {},
    }

    # ---- App 5A: 8x 2D Zero-Decode Compression (FLUX -> U -> DC-AE32 -> U -> FLUX @ 1024^2 OOD!) ----
    if "flux1" in rt.plugins and "dcae32" in rt.plugins:
        c2 = _load_p1_2d_v3(["flux1"], split="ood", load_pixels=True)
        if smoke:
            c2 = {k: v[:2] for k, v in c2.items()}
        gt2 = c2["pixels"].float()
        rt.attach_only(["flux1", "dcae32"], for_3d=False)
        zf_rt_list, lats_c = [], []
        for i in range(c2["flux1"].shape[0]):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            zd, _ = rt.translate("flux1", "dcae32", c2["flux1"][i : i + 1], t_phys=1)
            zf_back, _ = rt.translate("dcae32", "flux1", zd, t_phys=1)
            torch.npu.synchronize()
            if i > 0 or smoke:
                lats_c.append((time.perf_counter() - t0) * 1000.0)
            zf_rt_list.append(zf_back.float().cpu())
        ad_fl = rt.attached_vaes.get("flux1") or load_vae_decoder_for_eval("flux1", device=rt.device, dtype=torch.bfloat16)
        ora_fl = decode_latents_batched(ad_fl, c2["flux1"], batch_size=1)
        rec_fl = decode_latents_batched(ad_fl, torch.cat(zf_rt_list, dim=0), batch_size=1)
        res["app5_compression_8x_2d"] = {
            "compression_ratio": "8x (16x128x128 -> 32x32x32)",
            "vs_gt": compute_image_metrics(rec_fl, gt2, lp_alex, rt.device, batch_size=2),
            "vs_flux_oracle": compute_image_metrics(rec_fl, ora_fl, lp_alex, rt.device, batch_size=2),
            "roundtrip_ms": round(float(np.median(lats_c)), 1),
        }
        print(f"  [App5:8x-2D-Comp] FLUX->U->DCAE32->U->FLUX: {res['app5_compression_8x_2d']}", flush=True)
        save_annotated_strip(
            [("GT 1024^2", gt2[0]), (f"v8 8x Zero-Decode Comp ({res['app5_compression_8x_2d']['vs_gt']['psnr']:.2f}dB/LP {res['app5_compression_8x_2d']['vs_gt']['lpips']:.3f})", rec_fl[0]), ("FLUX Oracle", ora_fl[0])],
            out_dir / "app5_8x_2d_comp_img0.jpg",
            banner="App 5A: 8x 2D Zero-Decode Compression (FLUX -> U -> DC-AE32 -> U -> FLUX)",
            panel_w=520,
        )
        rt.detach_all_grafts()

    # ---- App 5B: 4x 3D Zero-Decode Compression (Wan 2.1 -> U -> LTX-2.3 -> U -> Wan 2.1 @ 480p OOD-HR!) ----
    if "wan21" in rt.plugins and "ltx23" in rt.plugins:
        c3 = load_video_cache(["wan21"], split="ood_hr", load_pixels=True)
        if smoke:
            c3 = {k: v[:1] for k, v in c3.items()}
        gt3 = c3["pixels"].float()
        rt.attach_only(["wan21", "ltx23"], for_3d=True)
        zw_rt_list, lats_c3 = [], []
        for i in range(c3["wan21"].shape[0]):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            zl, _ = rt.translate("wan21", "ltx23", c3["wan21"][i : i + 1], t_phys=33)
            zw_back, _ = rt.translate("ltx23", "wan21", zl, t_phys=33)
            torch.npu.synchronize()
            if i > 0 or smoke:
                lats_c3.append((time.perf_counter() - t0) * 1000.0)
            zw_rt_list.append(zw_back.float().cpu())
        ad_w = rt.attached_vaes.get("__anchor_wan21__") or load_3d_vae_decoder("wan21", device=rt.device, dtype=torch.bfloat16)
        ora_w = rt.run_lowmem_decode(ad_w, lambda: decode_video_latents_bs1(ad_w, c3["wan21"].float(), t_phys=33))
        rec_w = rt.run_lowmem_decode(ad_w, lambda: decode_video_latents_bs1(ad_w, torch.cat(zw_rt_list, dim=0), t_phys=33))
        res["app5_compression_4x_3d"] = {
            "compression_ratio": "3.6x-4x (16x9x60x104 -> 128x5x15x26)",
            "vs_gt": compute_video_metrics(rec_w, gt3, lp_alex),
            "vs_wan21_oracle": compute_video_metrics(rec_w, ora_w, lp_alex),
            "roundtrip_ms": round(float(np.median(lats_c3)), 1),
        }
        print(f"  [App5:4x-3D-Comp] Wan2.1->U->LTX-2.3->U->Wan2.1: {res['app5_compression_4x_3d']}", flush=True)
        save_annotated_strip(
            [("GT 480p", gt3[0, :, 16]), (f"v8 4x 3D Comp ({res['app5_compression_4x_3d']['vs_gt']['psnr']:.2f}dB/LP {res['app5_compression_4x_3d']['vs_gt']['lpips']:.3f})", rec_w[0, :, 16]), ("Wan2.1 Oracle", ora_w[0, :, 16])],
            out_dir / "app5_4x_3d_comp_clip0_f16.jpg",
            banner="App 5B: 4x 3D Zero-Decode Compression (Wan 2.1 -> U -> LTX-2.3 -> U -> Wan 2.1)",
            panel_w=520,
        )
        rt.detach_all_grafts()

    # ---- App 6 (UniLatent Exclusive Killer App): Native Cross-Model Latent Compositing inside U ----
    vis_u = out_dir / "app6_u_compositing"
    vis_u.mkdir(parents=True, exist_ok=True)
    c3_u = load_video_cache([v for v in ["minimax_h3", "hunyuan", "ltx23", "wan21"] if v in rt.plugins], split="ood_hr", load_pixels=True)
    gt3_u = c3_u["pixels"].float()
    n_u = 1 if smoke else min(6, gt3_u.shape[0])
    h_lat, w_lat = 60, 104
    yy, xx = torch.meshgrid(torch.linspace(0.0, 1.0, h_lat, device=rt.device), torch.linspace(0.0, 1.0, w_lat, device=rt.device), indexing="ij")
    m_split = torch.sigmoid((0.5 - xx) * 14.0)[None, None, None, :, :].expand(1, 1, 9, h_lat, w_lat)
    m_box = (torch.sigmoid((xx - 0.25) * 18.0) * torch.sigmoid((0.75 - xx) * 18.0) * torch.sigmoid((yy - 0.20) * 18.0) * torch.sigmoid((0.80 - yy) * 18.0))[None, None, None, :, :].expand(1, 1, 9, h_lat, w_lat)
    m_split_px = F.interpolate(m_split[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2).cpu()
    m_box_px = F.interpolate(m_box[:, :, 0], size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2).cpu()

    for tag_c, va, vb in [("3d_h3_plus_wan21", "minimax_h3", "wan21"), ("3d_hunyuan_plus_ltx23", "hunyuan", "ltx23")]:
        if va not in c3_u or vb not in c3_u:
            continue
        rt.attach_only([va, vb, "wan21"], for_3d=True)
        z_mix_list, gt_comp_list = [], []
        for i in range(n_u):
            j = (i + 3) % gt3_u.shape[0]
            ua = rt.encode_u(va, c3_u[va][i : i + 1], t_phys=33)
            ub = rt.encode_u(vb, c3_u[vb][j : j + 1], t_phys=33)
            um = m_split.to(ua.dtype) * ua + (1.0 - m_split.to(ua.dtype)) * ub
            zm = rt.decode_u("wan21", um, t_phys=33)
            z_mix_list.append(zm.float().cpu())
            gt_comp_list.append(m_split_px * gt3_u[i : i + 1] + (1.0 - m_split_px) * gt3_u[j : j + 1])
        ad_w = rt.attached_vaes.get("__anchor_wan21__") or load_3d_vae_decoder("wan21", device=rt.device, dtype=torch.bfloat16)
        recs = rt.run_lowmem_decode(ad_w, lambda: decode_video_latents_bs1(ad_w, torch.cat(z_mix_list, dim=0), t_phys=33))
        gts = torch.cat(gt_comp_list, dim=0)
        m_u = compute_video_metrics(recs, gts, lp_alex)
        res["app6_u_compositing"][tag_c] = m_u
        print(f"  [App6:U-Comp {tag_c}] {m_u}", flush=True)
        save_annotated_strip(
            [(f"Src A ({va})", gt3_u[0, :, 16]), (f"Src B ({vb})", gt3_u[3 % gt3_u.shape[0], :, 16]), (f"v8 U-Composite ({m_u['psnr']:.2f}dB/LP {m_u['lpips']:.3f})", recs[0, :, 16]), ("Pixel-Blend Ref", gts[0, :, 16])],
            vis_u / f"app6_{tag_c}_f16.jpg",
            banner=f"UniLatent-FM v8 Exclusive: Zero-Decode 3D+3D Compositing inside U | {va} + {vb} -> Wan2.1",
            panel_w=460,
        )
        save_side_by_side_mp4(
            [(f"v8 Zero-Decode {va}+{vb} in U", recs[:1]), ("Pixel-Space Blend Ref", gts[:1])],
            vis_u / f"app6_{tag_c}.mp4",
            banner=f"UniLatent-FM v8 Zero-Decode Compositing inside U | {va}+{vb}",
        )
        rt.detach_all_grafts()

    # Cross-Modal 2D FLUX.1 (T=1) + 3D Wan 2.1 (T=33) -> Wan 2.1 inside U (box PiP!)
    if "flux1" in rt.plugins and "wan21" in rt.plugins:
        c2_cm = _load_p1_2d_v3(["flux1"], split="ood", load_pixels=True)
        ad_fl = load_vae_decoder_for_eval("flux1", device=rt.device, dtype=torch.bfloat16)
        x2_hr = F.interpolate(c2_cm["pixels"][:n_u].float(), size=(480, 832), mode="bicubic", align_corners=False).clamp(-1.0, 1.0)
        z_fl_hr = torch.cat([ad_fl.encode_raw(x2_hr[k : k + 1].unsqueeze(2).to(rt.device, dtype=torch.bfloat16))[:, :, 0].float().cpu() for k in range(n_u)], dim=0)
        del ad_fl
        clear_npu()

        rt.attach_only(["flux1", "wan21"], for_3d=False)
        u2_list = [rt.encode_u("flux1", z_fl_hr[k : k + 1], t_phys=1).repeat(1, 1, 9, 1, 1).float().cpu() for k in range(n_u)]
        rt.detach_all_grafts()

        z_cm_list, gt_cm_list = [], []
        for i in range(n_u):
            j = (i + 1) % gt3_u.shape[0]
            u3 = rt.encode_u("wan21", c3_u["wan21"][j : j + 1], t_phys=33)
            u2 = u2_list[i].to(rt.device, dtype=u3.dtype)
            um = m_box.to(u3.dtype) * u2 + (1.0 - m_box.to(u3.dtype)) * u3
            z_cm_list.append(rt.decode_u("wan21", um, t_phys=33).float().cpu())
            fg_v = x2_hr[i : i + 1].unsqueeze(2).repeat(1, 1, 33, 1, 1)
            gt_cm_list.append(m_box_px * fg_v + (1.0 - m_box_px) * gt3_u[j : j + 1])
        ad_w = load_3d_vae_decoder("wan21", device=rt.device, dtype=torch.bfloat16)
        recs = decode_video_latents_bs1(ad_w, torch.cat(z_cm_list, dim=0), t_phys=33)
        del ad_w
        clear_npu()
        gts = torch.cat(gt_cm_list, dim=0)
        m_cm = compute_video_metrics(recs, gts, lp_alex)
        res["app6_u_compositing"]["crossmodal_2d_flux_on_3d_wan21_box"] = m_cm
        print(f"  [App6:CrossModal-U-Comp] 2D FLUX + 3D Wan2.1 -> Wan2.1: {m_cm}", flush=True)
        save_annotated_strip(
            [("2D FLUX Still", x2_hr[0]), ("3D Wan2.1 Video f16", gt3_u[1 % gt3_u.shape[0], :, 16]), (f"v8 Cross-Modal U-Comp ({m_cm['psnr']:.2f}dB)", recs[0, :, 16]), ("Pixel-Blend Ref", gts[0, :, 16])],
            vis_u / "app6_crossmodal_2dflux_on_3dwan21_f16.jpg",
            banner="UniLatent-FM v8 Exclusive: Cross-Modal 2D FLUX (T=1) + 3D Wan 2.1 (T=33) in U",
            panel_w=460,
        )
        save_side_by_side_mp4(
            [("v8 2D FLUX + 3D Wan2.1 in U", recs[:1]), ("Pixel-Blend Ref", gts[:1])],
            vis_u / "app6_crossmodal_2dflux_on_3dwan21.mp4",
            banner="UniLatent-FM v8 Cross-Modal 2D+3D Compositing inside U",
        )

    # ---- App 4A & 4B: Frozen SDXL 1.0 Base SDEdit + Masked Latent Inpainting @ 1024^2 ----
    if "flux1" in rt.plugins and "sdxl" in rt.plugins and "dcae32" in rt.plugins:
        from diffusers import EulerDiscreteScheduler, StableDiffusionXLImg2ImgPipeline

        c2_ed = _load_p1_2d_v3(["flux1", "dcae32", "sdxl"], split="ood", load_pixels=True)
        n_ed = 1 if smoke else 6
        rt.attach_only(["flux1", "dcae32", "sdxl"], for_3d=False)
        z_fl2sx = torch.cat([rt.translate("flux1", "sdxl", c2_ed["flux1"][i : i + 1], t_phys=1)[0].float().cpu() for i in range(n_ed)], dim=0)
        z_dc2sx = torch.cat([rt.translate("dcae32", "sdxl", c2_ed["dcae32"][i : i + 1], t_phys=1)[0].float().cpu() for i in range(n_ed)], dim=0)
        z_sx_gt = c2_ed["sdxl"][:n_ed].float()
        rt.offload_to_cpu()

        # PixelRT reference latents
        ad_fl = load_vae_decoder_for_eval("flux1", device=rt.device, dtype=torch.bfloat16)
        ad_dc = load_vae_decoder_for_eval("dcae32", device=rt.device, dtype=torch.bfloat16)
        ad_sx = load_vae_decoder_for_eval("sdxl", device=rt.device, dtype=torch.bfloat16)
        z_fl2sx_rt = torch.cat([ad_sx.encode_raw(ad_fl.decode_raw(c2_ed["flux1"][i : i + 1].unsqueeze(2).to(rt.device, dtype=torch.bfloat16)).clamp(-1, 1))[:, :, 0].float().cpu() for i in range(n_ed)], dim=0)
        z_dc2sx_rt = torch.cat([ad_sx.encode_raw(ad_dc.decode_raw(c2_ed["dcae32"][i : i + 1].unsqueeze(2).to(rt.device, dtype=torch.bfloat16)).clamp(-1, 1))[:, :, 0].float().cpu() for i in range(n_ed)], dim=0)
        del ad_fl, ad_dc, ad_sx
        clear_npu()

        sdxl_candidates = [
            CL_ROOT / "models_sdxl_base",
            Path("/cache/zihaohe/temporal_face_illusion/models_sdxl_base"),
            Path("/cache/zihaohe/models_sdxl_base"),
        ]
        sdxl_path = next((p for p in sdxl_candidates if p.exists()), None)
        if sdxl_path is None:
            print("  [WARN] SDXL 1.0 Base model dir not found; skipping App 4A/4B!", flush=True)
        if sdxl_path is not None:
            print(f"  [App4A/4B] Loading SDXL 1.0 Base from {sdxl_path}...", flush=True)
            pipe_xl = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                str(sdxl_path), torch_dtype=torch.bfloat16, variant="fp16", use_safetensors=True, local_files_only=True
            ).to(rt.device)
            pipe_xl.scheduler = EulerDiscreteScheduler.from_config(pipe_xl.scheduler.config)
            pipe_xl.vae.to(dtype=torch.float32)
            sf_xl = float(pipe_xl.vae.config.scaling_factor)

            def _sdedit_xl(z_raw4: torch.Tensor, prompt: str, strength: float, steps: int, seed: int) -> torch.Tensor:
                pipe_xl.scheduler.set_timesteps(steps, device=rt.device)
                t_st = max(steps - min(int(steps * strength), steps), 0)
                t_steps = pipe_xl.scheduler.timesteps[t_st:]
                pe, npe, pp, npp = pipe_xl.encode_prompt(prompt=prompt, device=rt.device, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt="blurry, low quality, distorted, artifacts")
                add_t = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=rt.device, dtype=pe.dtype)
                added = {"text_embeds": torch.cat([npp, pp], dim=0), "time_ids": torch.cat([add_t, add_t], dim=0)}
                emb = torch.cat([npe, pe], dim=0)
                gen = torch.Generator(device="cpu").manual_seed(seed)
                noise = torch.randn(z_raw4.shape, generator=gen, dtype=torch.float32).to(rt.device, dtype=torch.bfloat16)
                lat = pipe_xl.scheduler.add_noise((z_raw4.to(rt.device) * sf_xl).to(torch.bfloat16), noise, t_steps[:1])
                for t in t_steps:
                    inp = pipe_xl.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                    np_out = pipe_xl.unet(inp, t, encoder_hidden_states=emb, added_cond_kwargs=added).sample
                    u_p, c_p = np_out.chunk(2)
                    lat = pipe_xl.scheduler.step(u_p + 7.5 * (c_p - u_p), t, lat).prev_sample
                return pipe_xl.vae.decode(lat.float() / sf_xl).sample.clamp(-1.0, 1.0).cpu()

            def _inpaint_xl(z_raw4: torch.Tensor, mask128: torch.Tensor, prompt: str, steps: int, seed: int) -> torch.Tensor:
                pipe_xl.scheduler.set_timesteps(steps, device=rt.device)
                t_steps = pipe_xl.scheduler.timesteps
                pe, npe, pp, npp = pipe_xl.encode_prompt(prompt=prompt, device=rt.device, num_images_per_prompt=1, do_classifier_free_guidance=True, negative_prompt="blurry, low quality, distorted, artifacts")
                add_t = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], device=rt.device, dtype=pe.dtype)
                added = {"text_embeds": torch.cat([npp, pp], dim=0), "time_ids": torch.cat([add_t, add_t], dim=0)}
                emb = torch.cat([npe, pe], dim=0)
                gen = torch.Generator(device="cpu").manual_seed(seed)
                z0_s = (z_raw4.to(rt.device) * sf_xl).to(torch.bfloat16)
                noise = torch.randn(z0_s.shape, generator=gen, dtype=torch.float32).to(rt.device, dtype=torch.bfloat16)
                lat = noise * pipe_xl.scheduler.init_noise_sigma
                m = mask128.to(rt.device, dtype=torch.bfloat16)
                for i_t, t in enumerate(t_steps):
                    inp = pipe_xl.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                    np_out = pipe_xl.unet(inp, t, encoder_hidden_states=emb, added_cond_kwargs=added).sample
                    u_p, c_p = np_out.chunk(2)
                    lat = pipe_xl.scheduler.step(u_p + 8.0 * (c_p - u_p), t, lat).prev_sample
                    if i_t < len(t_steps) - 1:
                        z_bg = pipe_xl.scheduler.add_noise(z0_s, noise, t_steps[i_t + 1 : i_t + 2])
                        lat = m * lat + (1.0 - m) * z_bg
                    else:
                        lat = m * lat + (1.0 - m) * z0_s
                return pipe_xl.vae.decode(lat.float() / sf_xl).sample.clamp(-1.0, 1.0).cpu()

            prompts_xl = [
                "Oil painting style, rich impasto brushwork, warm dramatic museum lighting, masterpiece",
                "Cyberpunk neon rain reflections, crisp glowing atmospheric lighting, cinematic photography",
                "Watercolor architectural illustration, delicate ink outlines, crisp bright paper texture",
                "Golden sunset cinema look, warm volumetric light rays, sharp detailed photography",
                "Studio Ghibli inspired hand-painted anime scenery, vivid crisp colors, clean linework",
                "High-contrast editorial monochrome film photography, silver gelatin texture, crisp shadows",
            ]
            steps_xl = 6 if smoke else 30
            vis_ed = out_dir / "app4_sdxl_edit"
            vis_ed.mkdir(parents=True, exist_ok=True)

            # SDEdit
            for src_nm, z_ou_a, z_rt_a in [("flux1", z_fl2sx, z_fl2sx_rt), ("dcae32", z_dc2sx, z_dc2sx_rt)]:
                ou_ims, rt_ims, or_ims = [], [], []
                for i in range(n_ed):
                    sd = 2027 + i * 17
                    ou_ims.append(_sdedit_xl(z_ou_a[i : i + 1], prompts_xl[i % len(prompts_xl)], 0.45, steps_xl, sd))
                    rt_ims.append(_sdedit_xl(z_rt_a[i : i + 1], prompts_xl[i % len(prompts_xl)], 0.45, steps_xl, sd))
                    or_ims.append(_sdedit_xl(z_sx_gt[i : i + 1], prompts_xl[i % len(prompts_xl)], 0.45, steps_xl, sd))
                ou_c, rt_c, or_c = torch.cat(ou_ims, 0), torch.cat(rt_ims, 0), torch.cat(or_ims, 0)
                res["app4a_sdxl_sdedit_1024"][f"{src_nm}->SDXL"] = {
                    "vs_pixelrt": compute_image_metrics(ou_c, rt_c, lp_alex, rt.device, batch_size=1),
                    "vs_sdxl_oracle": compute_image_metrics(ou_c, or_c, lp_alex, rt.device, batch_size=1),
                }
                print(f"  [App4A:SDXL-SDEdit] {src_nm}->SDXL: {res['app4a_sdxl_sdedit_1024'][f'{src_nm}->SDXL']}", flush=True)
                save_annotated_strip(
                    [("Input GT", c2_ed["pixels"][0].float()), ("PixelRT + SDXL", rt_c[0]), (f"v8 {src_nm}->SDXL ({res['app4a_sdxl_sdedit_1024'][f'{src_nm}->SDXL']['vs_pixelrt']['psnr']:.2f}dB)", ou_c[0]), ("SDXL Oracle", or_c[0])],
                    vis_ed / f"app4a_sdedit_{src_nm}_img0.jpg",
                    banner=f"App 4A: Zero-Decode {src_nm}->SDXL 1024^2 SDEdit",
                    panel_w=460,
                )

            # Masked Latent Inpainting (center box 36..92 in 128x128 latent space!)
            mask128 = torch.zeros((1, 1, 128, 128), dtype=torch.float32)
            mask128[:, :, 36:92, 36:92] = 1.0
            inpaint_p = "A gleaming ornate antique brass telescope resting smoothly in the scene, photorealistic, matching lighting"
            for src_nm, z_ou_a, z_rt_a in [("flux1", z_fl2sx, z_fl2sx_rt), ("dcae32", z_dc2sx, z_dc2sx_rt)]:
                ou_ims, rt_ims = [], []
                for i in range(n_ed):
                    sd = 3027 + i * 29
                    ou_ims.append(_inpaint_xl(z_ou_a[i : i + 1], mask128, inpaint_p, steps_xl, sd))
                    rt_ims.append(_inpaint_xl(z_rt_a[i : i + 1], mask128, inpaint_p, steps_xl, sd))
                ou_c, rt_c = torch.cat(ou_ims, 0), torch.cat(rt_ims, 0)
                res["app4b_sdxl_inpaint_1024"][f"{src_nm}->SDXL"] = {
                    "vs_pixelrt": compute_image_metrics(ou_c, rt_c, lp_alex, rt.device, batch_size=1),
                }
                print(f"  [App4B:SDXL-Inpaint] {src_nm}->SDXL: {res['app4b_sdxl_inpaint_1024'][f'{src_nm}->SDXL']}", flush=True)
                save_annotated_strip(
                    [("Input GT", c2_ed["pixels"][0].float()), ("PixelRT + SDXL Inpaint", rt_c[0]), (f"v8 {src_nm}->SDXL Inpaint ({res['app4b_sdxl_inpaint_1024'][f'{src_nm}->SDXL']['vs_pixelrt']['psnr']:.2f}dB)", ou_c[0])],
                    vis_ed / f"app4b_inpaint_{src_nm}_img0.jpg",
                    banner=f"App 4B: Zero-Decode {src_nm}->SDXL 1024^2 Masked Latent Inpainting",
                    panel_w=520,
                )
            del pipe_xl
            clear_npu()

        rt.reload_to_npu()

    # ---- App 4C: 3D-to-2D Cross-Frame V2V Editing (H3 / Hunyuan / CogVideoX -> Frozen SD 2.1 @ 448x768) ----
    sd21_candidates = [
        Path("/cache/cici/insave_benchmark/models/stable-diffusion-2-1-base"),
        Path("/cache/zihaohe/stable-diffusion-2-1-base"),
    ]
    sd21_path = next((p for p in sd21_candidates if p.exists()), None)
    if sd21_path is None:
        print("  [WARN] SD 2.1 Base model dir not found; skipping App 4C!", flush=True)
    if sd21_path is not None and "sd21" in rt.plugins:
        from diffusers import DDIMScheduler, StableDiffusionImg2ImgPipeline
        try:
            from eval_app5_v2v_3d_to_2d import CrossFrameAttnProcessor
        except Exception:
            class CrossFrameAttnProcessor:
                def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
                    residual = hidden_states
                    is_cross = encoder_hidden_states is not None
                    if attn.spatial_norm is not None:
                        hidden_states = attn.spatial_norm(hidden_states, temb)
                    inp_ndim = hidden_states.ndim
                    if inp_ndim == 4:
                        b, c, h, w = hidden_states.shape
                        hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
                    b, seq_len, _ = hidden_states.shape
                    if attn.group_norm is not None:
                        hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
                    q = attn.to_q(hidden_states)
                    enc_s = hidden_states if not is_cross else (attn.norm_encoder_hidden_states(encoder_hidden_states) if attn.norm_cross else encoder_hidden_states)
                    k = attn.to_k(enc_s)
                    v = attn.to_v(enc_s)
                    if not is_cross and b >= 4 and (b % 2 == 0):
                        nf_h = b // 2
                        def _cf(t):
                            u_p, c_p = t[:nf_h], t[nf_h:]
                            p0 = torch.cat([u_p[0:1].expand(nf_h, -1, -1), u_p[torch.clamp(torch.arange(nf_h, device=t.device) - 1, min=0)]], dim=1)
                            p1 = torch.cat([c_p[0:1].expand(nf_h, -1, -1), c_p[torch.clamp(torch.arange(nf_h, device=t.device) - 1, min=0)]], dim=1)
                            return torch.cat([p0, p1], dim=0)
                        k, v = _cf(k), _cf(v)
                    q = attn.head_to_batch_dim(q)
                    k = attn.head_to_batch_dim(k)
                    v = attn.head_to_batch_dim(v)
                    probs = attn.get_attention_scores(q, k, attention_mask)
                    out_h = attn.batch_to_head_dim(torch.bmm(probs, v))
                    out_h = attn.to_out[1](attn.to_out[0](out_h))
                    if inp_ndim == 4:
                        out_h = out_h.transpose(-1, -2).reshape(b, c, h, w)
                    if attn.residual_connection:
                        out_h = out_h + residual
                    return out_h / attn.rescale_output_factor

        from unilatent.model_fm import e_kl_trunk_from_2x, u_to_wan21

        def _decode_u3d_to_2d_keyframes(u_5d: torch.Tensor, tgt_2d: str, key_frames: List[int]) -> torch.Tensor:
            """Zero-pixel-decode 3D->2D keyframe extraction via bit-exact 3D causal Wan up_blocks[1] (2x mid-hierarchy)."""
            ep = rt.plugins[tgt_2d].endpoint
            kl_ad, wan_ad = ep._runtime_vae[0], ep._anchor_vae[0]
            u_dev = u_5d.to(rt.device, dtype=torch.bfloat16)
            zw = u_to_wan21(u_dev)
            wm = wan_ad.model
            wm.clear_cache()
            x = wm.post_quant_conv(zw.to(device=wan_ad.device, dtype=wan_ad.dtype))
            dec = wm.decoder
            f2_chunks = []
            for ci in range(x.shape[2]):
                wm._conv_idx = [0]
                fc, fi = wm._feat_map, wm._conv_idx
                h = x[:, :, ci : ci + 1]
                idx = fi[0]
                cx = h[:, :, -2:].clone()
                if cx.shape[2] < 2 and fc[idx] is not None:
                    cx = torch.cat([fc[idx][:, :, -1:].to(cx.device), cx], dim=2)
                h = dec.conv_in(h, fc[idx])
                fc[idx] = cx
                fi[0] += 1
                h = dec.mid_block(h, feat_cache=fc, feat_idx=fi)
                h = dec.up_blocks[0](h, feat_cache=fc, feat_idx=fi, first_chunk=(ci == 0))
                h = dec.up_blocks[1](h, feat_cache=fc, feat_idx=fi, first_chunk=(ci == 0))
                f2_chunks.append(h)
            wm.clear_cache()
            f2_all = torch.cat(f2_chunks, dim=2)  # [1, 192, 33, H/2, W/2]
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                h_dec_all, _ = rt.f_decs[tgt_2d](u_dev, return_aux=False)
                z_list = []
                for kf in key_frames:
                    k_slot = 0 if kf == 0 else min(1 + (kf - 1) // 4, h_dec_all.shape[2] - 1)
                    fw_2d = f2_all[:, :, kf]
                    fw_n = ((fw_2d.float() - ep.f2_in_mean) / ep.f2_in_std).to(u_dev.dtype)
                    f2_lin = ep.lin_f2(fw_n)
                    h0 = ep.stem(fw_n)
                    for blk in ep.enc0:
                        h0 = blk(h0)
                    s0 = h0
                    h1 = ep.down1(h0)
                    for blk in ep.enc1:
                        h1 = blk(h1)
                    s1 = h1
                    h2 = ep.down2(h1)
                    hd2 = h_dec_all[:, :, k_slot]
                    if hd2.shape[-2:] != h2.shape[-2:]:
                        hd2 = F.interpolate(hd2.float(), size=h2.shape[-2:], mode="bilinear", align_corners=False).to(h2.dtype)
                    h2 = h2 + torch.tanh(ep.dec_gate) * ep.dec_proj(hd2)
                    for blk in ep.enc2:
                        h2 = blk(h2)
                    s2 = h2
                    h3 = ep.down3(h2)
                    for blk in ep.bot3:
                        h3 = blk(h3)
                    u2 = ep.up2_proj(F.interpolate(h3.float(), size=s2.shape[-2:], mode="bilinear", align_corners=False).to(h3.dtype))
                    u2 = ep.fuse2(torch.cat([u2, s2], dim=1))
                    for blk in ep.dec2:
                        u2 = blk(u2)
                    u1 = ep.up1_proj(F.interpolate(u2.float(), size=s1.shape[-2:], mode="bilinear", align_corners=False).to(u2.dtype))
                    u1 = ep.fuse1(torch.cat([u1, s1], dim=1))
                    for blk in ep.dec1:
                        u1 = blk(u1)
                    u0 = ep.up0_proj(F.interpolate(u1.float(), size=s0.shape[-2:], mode="bilinear", align_corners=False).to(u1.dtype))
                    u0 = ep.fuse0(torch.cat([u0, s0], dim=1))
                    for blk in ep.dec0:
                        u0 = blk(u0)
                    f2_pred = f2_lin + ep.head(u0) * ep.f2_out_std.to(u0.dtype)
                    zk = e_kl_trunk_from_2x(kl_ad, f2_pred.unsqueeze(2))[:, :, 0, 2:58, 4:100].float().cpu()
                    z_list.append(zk)
            return torch.cat(z_list, dim=0)  # [len(key_frames), 4, 56, 96]

        v2v_srcs = [v for v in ["minimax_h3", "hunyuan", "cogvideox"] if v in rt.plugins]
        if smoke:
            v2v_srcs = v2v_srcs[:1]
        c3_cf = load_video_cache(v2v_srcs, split="ood_hr", load_pixels=True)  # 33x480x832 -> crop 448x768 (16:464, 32:800)
        n_cf = 1 if smoke else 4
        key_f_ids = list(range(0, 33, 4))  # [0, 4, 8, 12, 16, 20, 24, 28, 32]
        z_sd21_ou: Dict[str, List[torch.Tensor]] = {v: [] for v in v2v_srcs}
        z_sd21_rt: Dict[str, List[torch.Tensor]] = {v: [] for v in v2v_srcs}
        for v in v2v_srcs:
            rt.attach_only([v, "wan21"], for_3d=True)
            u_list = [rt.encode_u(v, c3_cf[v][i : i + 1], t_phys=33).float().cpu() for i in range(n_cf)]
            rt.detach_all_grafts()
            rt.attach_only(["sd21"], for_3d=False)
            for i in range(n_cf):
                z_sd21_ou[v].append(_decode_u3d_to_2d_keyframes(u_list[i], "sd21", key_f_ids))
            rt.detach_all_grafts()
        rt.offload_to_cpu()

        ad_s21 = load_vae_decoder_for_eval("sd21", device=rt.device, dtype=torch.bfloat16)
        for v in v2v_srcs:
            ad_v = load_3d_vae_decoder(v, device=rt.device, dtype=torch.bfloat16)
            for i in range(n_cf):
                xv = ad_v.decode_raw(c3_cf[v][i : i + 1].to(rt.device, dtype=torch.bfloat16)).clamp(-1.0, 1.0)[:, :, 0:33:4, 16:464, 32:800]
                xf = xv[0].permute(1, 0, 2, 3)  # [9, 3, 448, 768]
                zf = torch.cat([ad_s21.encode_raw(xf[t : t + 1].unsqueeze(2))[:, :, 0].float().cpu() for t in range(xf.shape[0])], dim=0)
                z_sd21_rt[v].append(zf)
            del ad_v
            clear_npu()
        del ad_s21
        clear_npu()

        print(f"  [App4C] Loading Frozen SD 2.1 + CrossFrameAttn from {sd21_path}...", flush=True)
        pipe21 = StableDiffusionImg2ImgPipeline.from_pretrained(str(sd21_path), torch_dtype=torch.bfloat16, safety_checker=None)
        pipe21.scheduler = DDIMScheduler.from_config(pipe21.scheduler.config)
        pipe21.unet.set_attn_processor(CrossFrameAttnProcessor())
        pipe21 = pipe21.to(rt.device)
        pipe21.vae.eval(); pipe21.unet.eval(); pipe21.text_encoder.eval()
        sf21 = float(pipe21.vae.config.scaling_factor)

        def _cf_edit_21(z_fchw: torch.Tensor, prompt: str, steps: int, seed: int) -> torch.Tensor:
            nf = z_fchw.shape[0]
            pipe21.scheduler.set_timesteps(steps, device=rt.device)
            t_st = max(steps - min(int(steps * 0.45), steps), 0)
            t_steps = pipe21.scheduler.timesteps[t_st:]
            pe, npe = pipe21.encode_prompt(prompt, device=rt.device, num_images_per_prompt=nf, do_classifier_free_guidance=True, negative_prompt="blurry, flickering, low quality, distorted")
            emb = torch.cat([npe, pe], dim=0)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            n_shared = torch.randn((1,) + tuple(z_fchw.shape[1:]), generator=gen, dtype=torch.float32)
            n_ind = torch.randn(z_fchw.shape, generator=gen, dtype=torch.float32)
            noise = (0.90 * n_shared + math.sqrt(1.0 - 0.81) * n_ind).to(rt.device, dtype=torch.bfloat16)
            lat = pipe21.scheduler.add_noise((z_fchw.to(rt.device) * sf21).to(torch.bfloat16), noise, t_steps[:1])
            for t in t_steps:
                inp = pipe21.scheduler.scale_model_input(torch.cat([lat, lat], dim=0), t)
                out = pipe21.unet(inp, t, encoder_hidden_states=emb, return_dict=False)[0]
                u_p, c_p = out.chunk(2)
                lat = pipe21.scheduler.step(u_p + 7.5 * (c_p - u_p), t, lat, return_dict=False)[0]
            frames = [pipe21.vae.decode(lat[k : k + 1] / sf21, return_dict=False)[0].float().clamp(-1.0, 1.0).cpu() for k in range(nf)]
            return torch.stack(frames, dim=2).squeeze(0).unsqueeze(0)  # [1, 3, F, H, W]

        vis_cf = out_dir / "app4c_3d_to_2d_v2v"
        vis_cf.mkdir(parents=True, exist_ok=True)
        cf_prompt = "Cinematic watercolor painting, vivid crisp lighting, cohesive artistic brushwork"
        steps_21 = 6 if smoke else 25
        for v in v2v_srcs:
            ou_vs, rt_vs = [], []
            for i in range(n_cf):
                ou_vs.append(_cf_edit_21(z_sd21_ou[v][i], cf_prompt, steps_21, seed=2027 + i * 23))
                rt_vs.append(_cf_edit_21(z_sd21_rt[v][i], cf_prompt, steps_21, seed=2027 + i * 23))
            m_cf = compute_video_metrics(torch.cat(ou_vs, 0), torch.cat(rt_vs, 0), lp_alex)
            res["app4c_3d_to_2d_v2v_sd21"][f"{v}->SD2.1"] = m_cf
            print(f"  [App4C:3D->2D-V2V] {v:10s}->SD2.1: {m_cf}", flush=True)
            save_annotated_strip(
                [("Input 448x768 f16", c3_cf["pixels"][0, :, 16, 16:464, 32:800].float()), ("PixelRT + SD2.1 CF-V2V", rt_vs[0][0, :, 4]), (f"v8 {v}->SD2.1 ({m_cf['psnr']:.2f}dB)", ou_vs[0][0, :, 4])],
                vis_cf / f"app4c_3d2d_{v}_f4.jpg",
                banner=f"App 4C: Zero-Decode 3D->2D Cross-Frame V2V | {v} -> Frozen SD 2.1",
                panel_w=520,
            )
            save_side_by_side_mp4(
                [("PixelRT + SD2.1 CF-V2V", rt_vs[0]), (f"v8 {v}->SD2.1 CF-V2V", ou_vs[0])],
                vis_cf / f"app4c_3d2d_{v}.mp4",
                fps=6,
                banner=f"App 4C: 3D->2D Cross-Frame V2V ({v} -> SD 2.1)",
            )
        del pipe21
        clear_npu()
        rt.reload_to_npu()

    atomic_json_write(res, out_dir / "parity_edit_comp.json")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", default="runs/fm_backbone")
    ap.add_argument("--out-dir", default="runs/fm_parity_v8")
    ap.add_argument("--plugins", nargs="*", default=DEFAULT_V8_PLUGINS)
    ap.add_argument("--tasks", default="core_2d,core_3d,resources,flash_sr,ti2v_5b,edit_comp")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    rt = V8Runtime(Path(args.pretrain_dir), args.plugins, device)
    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False) if any(t in tasks for t in ("core_2d", "core_3d")) else None

    summary_p = out_dir / "parity_suite_summary.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else {}

    t0 = time.time()
    if "core_2d" in tasks:
        summary["core_2d"] = task_core_2d(rt, out_dir, lp_alex, lp_vgg, args.smoke)
    if "core_3d" in tasks:
        summary["core_3d"] = task_core_3d(rt, out_dir, lp_alex, lp_vgg, args.smoke)
    if "resources" in tasks:
        summary["resources"] = task_resources(rt, out_dir, args.smoke)
    if "flash_sr" in tasks:
        summary["flash_sr"] = task_flash_sr(rt, out_dir, lp_alex, args.smoke)
    if "ti2v_5b" in tasks:
        summary["ti2v_5b"] = task_ti2v_5b(rt, out_dir, lp_alex, args.smoke)
    if "edit_comp" in tasks:
        summary["edit_comp"] = task_edit_comp(rt, out_dir, lp_alex, args.smoke)

    summary["last_tasks"] = tasks
    summary["wall_min"] = round((time.time() - t0) / 60.0, 2)
    atomic_json_write(summary, summary_p)
    print(f"\n=== UniLatent-FM v8 Parity Suite ({tasks}) COMPLETE in {summary['wall_min']:.2f} min -> {summary_p} ===", flush=True)


if __name__ == "__main__":
    main()
