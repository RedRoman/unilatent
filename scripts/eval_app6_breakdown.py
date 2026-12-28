import copy, json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_fm_v8_parity_suite import V8Runtime
from unilatent.data_3d import load_video_cache

@torch.no_grad()
def main():
    device = torch.device("npu:0")
    specs = [
        f"minimax_h3={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_minimax_h3_ema.pt",
        f"wan22={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_wan22_ema.pt",
        f"ltx23={REPO_ROOT}/runs/fm_adapters_v85/adapter_fm_ltx23_ema.pt",
        f"hunyuan={REPO_ROOT}/runs/fm_adapters_v8/adapter_fm_hunyuan_ema.pt",
    ]
    rt = V8Runtime(REPO_ROOT / "runs/fm_backbone", specs, device)
    _orig_get_ctx = rt.get_ctx
    def _safe_get_ctx(vae: str, direction: str, t_phys: int):
        try:
            return _orig_get_ctx(vae, direction, t_phys)
        except (FileNotFoundError, ValueError):
            return None
    rt.get_ctx = _safe_get_ctx

    c3 = load_video_cache(["minimax_h3", "hunyuan"], split="ood_hr", load_pixels=False)
    targets = ["wan21", "wan22", "ltx23"]
    rt.attach_only(["minimax_h3", "hunyuan"] + targets, for_3d=True)
    za = c3["minimax_h3"][:1]
    zb = c3["hunyuan"][1:2]

    h_u, w_u = 60, 104
    yy, xx = torch.meshgrid(torch.linspace(0.0, 1.0, h_u), torch.linspace(0.0, 1.0, w_u), indexing="ij")
    m_split_u = torch.sigmoid((0.5 - xx) * 14.0)[None, None, None, :, :].expand(1, 1, 9, h_u, w_u).to(device=device, dtype=torch.bfloat16)
    m_split_px = F.interpolate(m_split_u[:, :, 0].float(), size=(480, 832), mode="bilinear", align_corners=False).unsqueeze(2)

    def time_fn(fn, n=5):
        ts = []
        for i in range(n):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.npu.synchronize()
            t1 = time.perf_counter()
            if i > 0:
                ts.append((t1 - t0) * 1000.0)
        return round(float(np.median(ts)), 1), out

    enc_h3_ms, ua = time_fn(lambda: rt.encode_u("minimax_h3", za, t_phys=33))
    enc_hy_ms, ub = time_fn(lambda: rt.encode_u("hunyuan", zb, t_phys=33))
    um = m_split_u * ua + (1.0 - m_split_u) * ub

    dec_ms = {}
    for tc in targets:
        t_m, _ = time_fn(lambda _tc=tc: rt.decode_u(_tc, um, t_phys=33))
        dec_ms[tc] = t_m

    # Measure dynamic LoRA delta hot-swap cost on single resident W0 (add/sub B@A for one adapter)
    ck = torch.load(REPO_ROOT / "runs/fm_adapters_v85/adapter_fm_minimax_h3_ema.pt", map_location="cpu", weights_only=False)
    lora_sd = ck.get("lora_enc_state", {})
    lora_pairs = []
    scale = float(ck.get("lora_alpha", 64.0)) / max(int(ck.get("lora_rank", 64)), 1)
    f_enc_ref = rt.backbone.f_enc
    param_map = dict(f_enc_ref.named_parameters())
    for k, v in lora_sd.items():
        if k.endswith(".lora_A"):
            prefix = k[:-len(".lora_A")]
            bk = prefix + ".lora_B"
            wk = prefix + ".base.weight"
            if bk in lora_sd and wk in param_map:
                lora_pairs.append((param_map[wk], lora_sd[bk].to(device, dtype=torch.bfloat16), v.to(device, dtype=torch.bfloat16)))
    def _hot_swap_once():
        for w, b, a in lora_pairs:
            if w.ndim == 2:
                delta = (b @ a) * scale
            else:
                delta = (b.reshape(b.shape[0], -1) @ a.reshape(a.shape[0], -1)).reshape_as(w) * scale
            w.data.add_(delta)
            w.data.sub_(delta)
        return len(lora_pairs)
    hotswap_roundtrip_ms, n_lora_layers = time_fn(_hot_swap_once, n=5)
    hotswap_oneway_ms = round(hotswap_roundtrip_ms / 2.0, 2)

    # Direct wall-clock measurements of all 3 broadcast strategies (M=2 sources -> K=3 targets)
    def run_native():
        u1 = rt.encode_u("minimax_h3", za, t_phys=33)
        u2 = rt.encode_u("hunyuan", zb, t_phys=33)
        umm = m_split_u * u1 + (1.0 - m_split_u) * u2
        return [rt.decode_u(tc, umm, t_phys=33) for tc in targets]

    def run_cached_tgt():
        u1 = rt.encode_u("minimax_h3", za, t_phys=33)
        u2 = rt.encode_u("hunyuan", zb, t_phys=33)
        outs = []
        for tc in targets:
            z1 = rt.decode_u(tc, u1, t_phys=33)
            z2 = rt.decode_u(tc, u2, t_phys=33)
            mc = F.interpolate(m_split_px[:, :, 0], size=(z1.shape[-2], z1.shape[-1]), mode="area")[:, :, None, :, :].expand(1, 1, z1.shape[2], -1, -1).to(device=z1.device, dtype=z1.dtype)
            outs.append(mc * z1 + (1.0 - mc) * z2)
        return outs

    def run_pairwise():
        outs = []
        for tc in targets:
            u1 = rt.encode_u("minimax_h3", za, t_phys=33)
            u2 = rt.encode_u("hunyuan", zb, t_phys=33)
            z1 = rt.decode_u(tc, u1, t_phys=33)
            z2 = rt.decode_u(tc, u2, t_phys=33)
            mc = F.interpolate(m_split_px[:, :, 0], size=(z1.shape[-2], z1.shape[-1]), mode="area")[:, :, None, :, :].expand(1, 1, z1.shape[2], -1, -1).to(device=z1.device, dtype=z1.dtype)
            outs.append(mc * z1 + (1.0 - mc) * z2)
        return outs

    native_ms, _ = time_fn(run_native, n=4)
    cached_ms, _ = time_fn(run_cached_tgt, n=4)
    pairwise_ms, _ = time_fn(run_pairwise, n=4)

    # Also measure K=3 ALL non-anchor targets (wan22, ltx23, hunyuan) from (minimax_h3, wan21)
    targets_nonanchor = ["wan22", "ltx23", "hunyuan"]
    dec_hy_ms, _ = time_fn(lambda: rt.decode_u("hunyuan", um, t_phys=33))
    def run_native_na():
        u1 = rt.encode_u("minimax_h3", za, t_phys=33)
        u2 = rt.encode_u("hunyuan", zb, t_phys=33)
        umm = m_split_u * u1 + (1.0 - m_split_u) * u2
        return [rt.decode_u(tc, umm, t_phys=33) for tc in targets_nonanchor]
    def run_cached_na():
        u1 = rt.encode_u("minimax_h3", za, t_phys=33)
        u2 = rt.encode_u("hunyuan", zb, t_phys=33)
        outs = []
        for tc in targets_nonanchor:
            z1 = rt.decode_u(tc, u1, t_phys=33)
            z2 = rt.decode_u(tc, u2, t_phys=33)
            mc = F.interpolate(m_split_px[:, :, 0], size=(z1.shape[-2], z1.shape[-1]), mode="area")[:, :, None, :, :].expand(1, 1, z1.shape[2], -1, -1).to(device=z1.device, dtype=z1.dtype)
            outs.append(mc * z1 + (1.0 - mc) * z2)
        return outs
    def run_pairwise_na():
        outs = []
        for tc in targets_nonanchor:
            u1 = rt.encode_u("minimax_h3", za, t_phys=33)
            u2 = rt.encode_u("hunyuan", zb, t_phys=33)
            z1 = rt.decode_u(tc, u1, t_phys=33)
            z2 = rt.decode_u(tc, u2, t_phys=33)
            mc = F.interpolate(m_split_px[:, :, 0], size=(z1.shape[-2], z1.shape[-1]), mode="area")[:, :, None, :, :].expand(1, 1, z1.shape[2], -1, -1).to(device=z1.device, dtype=z1.dtype)
            outs.append(mc * z1 + (1.0 - mc) * z2)
        return outs
    native_na_ms, _ = time_fn(run_native_na, n=4)
    cached_na_ms, _ = time_fn(run_cached_na, n=4)
    pairwise_na_ms, _ = time_fn(run_pairwise_na, n=4)

    rt.detach_all_grafts()

    res = {
        "components_ms": {
            "enc_h3": enc_h3_ms,
            "enc_hunyuan": enc_hy_ms,
            "enc_total_M2": round(enc_h3_ms + enc_hy_ms, 1),
            "dec_wan21": dec_ms["wan21"],
            "dec_wan22": dec_ms["wan22"],
            "dec_ltx23": dec_ms["ltx23"],
            "dec_hunyuan": dec_hy_ms,
            "dec_total_K3": round(sum(dec_ms.values()), 1),
            "dec_total_K3_nonanchor": round(dec_ms["wan22"] + dec_ms["ltx23"] + dec_hy_ms, 1),
            "lora_hotswap_oneway_ms": hotswap_oneway_ms,
            "lora_hotswap_roundtrip_ms": hotswap_roundtrip_ms,
            "n_lora_layers_timed": n_lora_layers,
        },
        "k3_table10_targets": targets,
        "native_u_ms": native_ms,
        "cached_source_tgt_blend_ms": cached_ms,
        "independent_pairwise_tgt_blend_ms": pairwise_ms,
        "speedup_vs_cached_source_x": round(cached_ms / max(native_ms, 1e-3), 2),
        "speedup_vs_pairwise_x": round(pairwise_ms / max(native_ms, 1e-3), 2),
        "k3_all_nonanchor_targets": targets_nonanchor,
        "native_u_nonanchor_ms": native_na_ms,
        "cached_source_nonanchor_ms": cached_na_ms,
        "independent_pairwise_nonanchor_ms": pairwise_na_ms,
        "speedup_nonanchor_vs_cached_x": round(cached_na_ms / max(native_na_ms, 1e-3), 2),
        "speedup_nonanchor_vs_pairwise_x": round(pairwise_na_ms / max(native_na_ms, 1e-3), 2),
    }
    out_p = REPO_ROOT / "runs/w1_rand_lora/app6_broadcast_breakdown.json"
    out_p.write_text(json.dumps(res, indent=2))
    print("APP6 BREAKDOWN DONE:", json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
