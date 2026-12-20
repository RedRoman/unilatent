"""
Uniform Controlled Evaluator for W3 Ablations (Split Enc / Dec Checkpoints on MiniMax-H3 <-> Wan 2.1):
  - enc_* checkpoints (graft_enc=h3_vit18_wan4x_t2, graft_dec=""):
      1. Single-hop 480p OOD-HR (12 clips, 33f): H3 -> Wan 2.1 (overall + f0..f8 boundary PSNR + std)
      2. Zero-shot Two-Hop 480p OOD-HR (12 clips, 33f): H3 -> Wan 2.2 & H3 -> Hunyuan (using fixed frozen decoders!)
      3. 65-Frame Long-Horizon (12 clips, 65f @ 256^2): H3 -> Wan 2.1 (overall + f0..f8 boundary PSNR)
  - dec_* checkpoints (graft_enc="", graft_dec=wan4x_h3_t2):
      1. Single-hop 480p OOD-HR (12 clips, 33f): Wan 2.1 -> H3 (545.6x anisotropic decoder! overall + f0..f8 + std)
      2. 65-Frame Long-Horizon (12 clips, 65f @ 256^2): Wan 2.1 -> H3
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List

warnings.filterwarnings("ignore")

import lpips
import numpy as np
import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime, atomic_json_write, clear_npu
from unilatent.data_3d import compute_video_metrics, decode_video_latents_bs1, load_3d_vae_decoder, load_video_cache


def _slice_psnr(pred: torch.Tensor, gt: torch.Tensor, t_slice: slice) -> float:
    mse = float(((pred[:, :, t_slice].float() - gt[:, :, t_slice].float()) ** 2).mean().item())
    return round(10.0 * math.log10(4.0 / max(mse, 1e-10)), 3)


def _eval_video_full(pred: torch.Tensor, gt: torch.Tensor, lp_alex: lpips.LPIPS, lp_vgg: lpips.LPIPS) -> Dict:
    ma = compute_video_metrics(pred, gt, lp_alex)
    mv = compute_video_metrics(pred, gt, lp_vgg)
    per_clip = [
        round(10.0 * math.log10(4.0 / max(float(((pred[i : i + 1].float() - gt[i : i + 1].float()) ** 2).mean().item()), 1e-10)), 3)
        for i in range(pred.shape[0])
    ]
    ma["psnr_std"] = round(float(np.std(per_clip)), 3)
    ma["lpips_vgg"] = mv["lpips"]
    ma["f0_f8_psnr"] = _slice_psnr(pred, gt, slice(0, min(9, pred.shape[2])))
    ma["f9_end_psnr"] = _slice_psnr(pred, gt, slice(9, pred.shape[2])) if pred.shape[2] > 9 else ma["f0_f8_psnr"]
    return ma


@torch.no_grad()
def eval_split_ckpt(
    tag: str,
    ckpt_path: Path,
    c3_hr: Dict[str, torch.Tensor],
    c3_long: Dict[str, torch.Tensor],
    lp_alex: lpips.LPIPS,
    lp_vgg: lpips.LPIPS,
    device: torch.device,
    smoke: bool = False,
) -> Dict:
    is_enc = tag.startswith("enc_")
    specs = [
        f"minimax_h3={ckpt_path}",
        f"wan22={REPO_ROOT / 'runs/fm_adapters_v85/adapter_fm_wan22_ema.pt'}",
        f"hunyuan={REPO_ROOT / 'runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt'}",
    ]
    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", specs, device)
    _orig_get_ctx = rt.get_ctx
    def _safe_get_ctx(vae: str, direction: str, t_phys: int):
        try:
            return _orig_get_ctx(vae, direction, t_phys)
        except (FileNotFoundError, ValueError):
            return None
    rt.get_ctx = _safe_get_ctx

    n_hr = 2 if smoke else c3_hr["pixels"].shape[0]
    n_lg = 2 if smoke else c3_long["pixels"].shape[0]
    gt_hr = c3_hr["pixels"][:n_hr, :, :33].float()
    gt_lg = c3_long["pixels"][:n_lg, :, :65].float()

    preds_hr: Dict[str, torch.Tensor] = {}
    preds_lg: Dict[str, torch.Tensor] = {}

    if is_enc:
        rt.attach_only(["minimax_h3", "wan21"], for_3d=True)
        preds_hr["h3->wan21"] = torch.cat([rt.translate("minimax_h3", "wan21", c3_hr["minimax_h3"][i : i + 1], t_phys=33)[0].float().cpu() for i in range(n_hr)], dim=0)
        preds_lg["h3->wan21"] = torch.cat([rt.translate("minimax_h3", "wan21", c3_long["minimax_h3"][i : i + 1], t_phys=65)[0].float().cpu() for i in range(n_lg)], dim=0)
        rt.detach_all_grafts()

        for tgt_2h in ("wan22", "hunyuan"):
            rt.attach_only(["minimax_h3", tgt_2h], for_3d=True)
            preds_hr[f"h3->{tgt_2h}"] = torch.cat([rt.translate("minimax_h3", tgt_2h, c3_hr["minimax_h3"][i : i + 1], t_phys=33)[0].float().cpu() for i in range(n_hr)], dim=0)
            rt.detach_all_grafts()
        decode_plan = [
            ("wan21", ["h3->wan21"], ["h3->wan21"]),
            ("wan22", ["h3->wan22"], []),
            ("hunyuan", ["h3->hunyuan"], []),
        ]
    else:
        rt.attach_only(["minimax_h3", "wan21"], for_3d=True)
        preds_hr["wan21->h3"] = torch.cat([rt.translate("wan21", "minimax_h3", c3_hr["wan21"][i : i + 1], t_phys=33)[0].float().cpu() for i in range(n_hr)], dim=0)
        preds_lg["wan21->h3"] = torch.cat([rt.translate("wan21", "minimax_h3", c3_long["wan21"][i : i + 1], t_phys=65)[0].float().cpu() for i in range(n_lg)], dim=0)
        rt.detach_all_grafts()
        decode_plan = [("minimax_h3", ["wan21->h3"], ["wan21->h3"])]

    rt.offload_to_cpu()
    del rt
    clear_npu()

    ck_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    res: Dict = {
        "ckpt": ckpt_path.name,
        "steps": ck_meta.get("steps"),
        "train_min": ck_meta.get("train_min"),
        "lora_rank": ck_meta.get("lora_rank"),
        "cold_start": ck_meta.get("cold_start"),
        "pretrained_full_ft": ck_meta.get("pretrained_full_ft"),
        "ablate_phase_mode": ck_meta.get("ablate_phase_mode"),
        "ablate_loss_mode": ck_meta.get("ablate_loss_mode"),
        "hr_480p_33f": {},
        "long_256p_65f": {},
    }
    del ck_meta

    for tgt_vae, rkeys_hr, rkeys_lg in decode_plan:
        ad = load_3d_vae_decoder(tgt_vae, device=device, dtype=torch.bfloat16)
        ad.model.requires_grad_(False).eval()
        for rk in rkeys_hr:
            rec = decode_video_latents_bs1(ad, preds_hr[rk], t_phys=33)[:, :, :33]
            res["hr_480p_33f"][rk] = _eval_video_full(rec, gt_hr, lp_alex, lp_vgg)
            m = res["hr_480p_33f"][rk]
            print(f"  [{tag:16s} 480p {rk:11s}] PSNR={m['psnr']:.2f}+-{m['psnr_std']:.2f} (f0-8={m['f0_f8_psnr']:.2f}) tP={m['tpsnr']:.2f} Alex={m['lpips']:.4f} VGG={m['lpips_vgg']:.4f}", flush=True)
        for rk in rkeys_lg:
            rec = decode_video_latents_bs1(ad, preds_lg[rk], t_phys=65)[:, :, :65]
            res["long_256p_65f"][rk] = _eval_video_full(rec, gt_lg, lp_alex, lp_vgg)
            m = res["long_256p_65f"][rk]
            print(f"  [{tag:16s}  65f {rk:11s}] PSNR={m['psnr']:.2f}+-{m['psnr_std']:.2f} (f0-8={m['f0_f8_psnr']:.2f}) tP={m['tpsnr']:.2f} Alex={m['lpips']:.4f}", flush=True)
        del ad
        clear_npu()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--abl-dir", type=str, default="/cache/zihaohe/uni_latent_backbone/runs/w3_ablations")
    ap.add_argument("--out-json", type=str, default="/cache/zihaohe/uni_latent_backbone/runs/w3_ablations/w3_ablation_results.json")
    ap.add_argument("--tags", type=str, default="enc_ours,enc_1a_cold,enc_1b_fullft,enc_2a_noprior,enc_2b_r1,dec_ours,dec_3a_isomse,dec_3b_diag")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("npu:0")
    abl_dir = Path(args.abl_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    all_res = json.loads(out_json.read_text()) if out_json.exists() else {}

    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    c3_hr = load_video_cache(["minimax_h3", "wan21"], split="ood_hr", load_pixels=True)
    c3_long = load_video_cache(["minimax_h3", "wan21"], split="ood_long", load_pixels=True)

    for tag in [t.strip() for t in args.tags.split(",") if t.strip()]:
        ck = abl_dir / f"w3_{tag}.pt"
        if not ck.exists():
            print(f"[SKIP] Missing {ck}", flush=True)
            continue
        print(f"\n=== Evaluating W3 Ablation: {tag} ({ck.name}) ===", flush=True)
        all_res[tag] = eval_split_ckpt(tag, ck, c3_hr, c3_long, lp_alex, lp_vgg, device, smoke=args.smoke)
        atomic_json_write(all_res, out_json)

    print(f"\n[DONE] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
