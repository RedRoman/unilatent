import copy, json, sys, time, types, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
import numpy as np
import torch

BENCH = Path('/root/zihaohe_unilatent_bench')
sys.path.insert(0, str(BENCH / 'src'))
sys.path.insert(0, str(BENCH))

_lp = types.ModuleType('lpips'); _lp.LPIPS = object; sys.modules['lpips'] = _lp
from diffusers import AutoencoderKL, AutoencoderKLWan
from autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from unilatent.model_fm import (
    FMFoundationBackbone,
    FMAdapterPlugin,
    inject_lora_into_module,
    prepare_h3_graft_vae,
)
from unilatent.model_v4_sharp import get_v4_temporal_align_ctx
from unilatent.data_3d import VAE_SPECS_3D

class _SimpleAdapter:
    def __init__(self, model, device, dtype):
        self.model = model
        self.device = device
        self.dtype = dtype
    @torch.no_grad()
    def encode_raw(self, x):
        out = self.model.encode(x)
        return out.latent_dist.mean if hasattr(out, 'latent_dist') else out[0]
    @torch.no_grad()
    def decode_raw(self, z):
        out = self.model.decode(z)
        return out.sample if hasattr(out, 'sample') else out[0]

def bench_cuda(fn, warmup=2, iters=6):
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return round(float(np.median(ts)), 2), round(float(peak_gb), 2)

@torch.no_grad()
def main():
    device = torch.device('cuda:0')
    dtype = torch.bfloat16
    gpu_name = torch.cuda.get_device_name(0)
    print(f'=== NVIDIA Cross-Hardware Benchmark on {gpu_name} (CUDA {torch.version.cuda}, PyTorch {torch.__version__}) ===', flush=True)
    res = {'gpu': gpu_name, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'lora_hotswap_ms': {}, 'routes_3d_480p_33f': {}, 'routes_2d_1024': {}}

    bb = FMFoundationBackbone(base_dim=256, mid_dim=384, sub_dim=112, canonical_ch=16).to(device=device, dtype=dtype).eval()
    bb_params_m = round(sum(p.numel() for p in bb.parameters()) / 1e6, 2)
    print(f'  FMFoundationBackbone params: {bb_params_m}M', flush=True)

    # 1. LoRA Dynamic Hot-Swap latency (exact lowercase lora_a/lora_b across ALL wrapped conv/linear layers!)
    for rank in (48, 64):
        f_enc_copy = copy.deepcopy(bb.f_enc)
        inject_lora_into_module(f_enc_copy, rank=rank)
        lora_triplets = []
        for m in f_enc_copy.modules():
            if hasattr(m, 'lora_a') and hasattr(m, 'lora_b') and hasattr(m, 'base'):
                lora_triplets.append((m.base.weight, m.lora_b.weight.detach().to(device, dtype), m.lora_a.weight.detach().to(device, dtype), float(m.scale)))
        def _swap_half():
            for w, b, a, sc in lora_triplets:
                if w.ndim == 2:
                    delta = (b @ a) * sc
                else:
                    delta = (b.reshape(b.shape[0], -1) @ a.reshape(a.shape[0], -1)).reshape_as(w) * sc
                w.data.add_(delta)
                w.data.sub_(delta)
        rt_ms, _ = bench_cuda(_swap_half, warmup=3, iters=12)
        res['lora_hotswap_ms'][f'r{rank}_half_ms'] = round(rt_ms / 2.0, 2)
        res['lora_hotswap_ms'][f'r{rank}_both_ms'] = round(rt_ms, 2)
        res['lora_hotswap_ms'][f'r{rank}_n_layers'] = len(lora_triplets)
        print(f'  [LoRA Hot-Swap r={rank}] {len(lora_triplets)} layers: {rt_ms/2.0:.2f} ms/half ({rt_ms:.2f} ms both)', flush=True)
        del f_enc_copy; torch.cuda.empty_cache()

    # 2. 2D 1024x1024 Benchmark: FLUX.1 -> Wan 2.1 & FLUX.1 -> SDXL (Pure-IO, Full Graft, PixelRT)
    flux_cfg = json.loads((BENCH / 'flux_config.json').read_text())
    sdxl_cfg = json.loads((BENCH / 'sdxl_config.json').read_text())
    flux_m = AutoencoderKL.from_config(flux_cfg).to(device=device, dtype=dtype).eval()
    sdxl_m = AutoencoderKL.from_config(sdxl_cfg).to(device=device, dtype=dtype).eval()
    wan21_m = AutoencoderKLWan(
        base_dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
        attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0,
    ).to(device=device, dtype=dtype).eval()
    ad_fl = _SimpleAdapter(flux_m, device, dtype)
    ad_sx = _SimpleAdapter(sdxl_m, device, dtype)
    ad_w21 = _SimpleAdapter(wan21_m, device, dtype)
    print(f'  2D/Anchor VAEs: FLUX={sum(p.numel() for p in flux_m.parameters())/1e6:.1f}M, SDXL={sum(p.numel() for p in sdxl_m.parameters())/1e6:.1f}M, Wan2.1={sum(p.numel() for p in wan21_m.parameters())/1e6:.1f}M', flush=True)

    z_fl_4d = torch.randn(1, 16, 128, 128, device=device, dtype=dtype)
    z_fl_5d = z_fl_4d.unsqueeze(2)

    def _prt_fl_w21():
        x = flux_m.decode(z_fl_4d).sample.unsqueeze(2)
        return wan21_m.encode(x).latent_dist.mean
    def _prt_fl_sx():
        x = flux_m.decode(z_fl_4d).sample
        return sdxl_m.encode(x).latent_dist.mean
    t_prt_fl_w21, h_prt_fl_w21 = bench_cuda(_prt_fl_w21, warmup=2, iters=6)
    t_prt_fl_sx, h_prt_fl_sx = bench_cuda(_prt_fl_sx, warmup=2, iters=6)

    pl_fl_pio = FMAdapterPlugin(VAE_SPECS_3D['flux1'], base_dim=256, stem_dim=192, k_t=5).to(device=device, dtype=dtype).eval()
    pl_sx_pio = FMAdapterPlugin(VAE_SPECS_3D['sdxl'], base_dim=256, stem_dim=192, k_t=5).to(device=device, dtype=dtype).eval()
    def _pio_fl_w21():
        return pl_fl_pio.encode(bb.f_enc, z_fl_5d, t_phys=1)
    def _pio_fl_sx():
        u = pl_fl_pio.encode(bb.f_enc, z_fl_5d, t_phys=1)
        return pl_sx_pio.decode(bb.f_dec, u, t_phys=1)
    t_pio_fl_w21, h_pio_fl_w21 = bench_cuda(_pio_fl_w21, warmup=2, iters=6)
    t_pio_fl_sx, h_pio_fl_sx = bench_cuda(_pio_fl_sx, warmup=2, iters=6)

    pl_fl_gr = FMAdapterPlugin(VAE_SPECS_3D['flux1'], base_dim=256, stem_dim=192, k_t=5, graft_enc='flux4x_wan4x').to(device=device, dtype=dtype).eval()
    pl_fl_gr.attach_graft_vae(ad_fl); pl_fl_gr.attach_anchor_vae(ad_w21)
    pl_sx_gr = FMAdapterPlugin(VAE_SPECS_3D['sdxl'], base_dim=256, stem_dim=192, k_t=5, graft_dec='wan2x_sdxl2x').to(device=device, dtype=dtype).eval()
    pl_sx_gr.attach_graft_vae(ad_sx); pl_sx_gr.attach_anchor_vae(ad_w21)
    def _gr_fl_w21():
        return pl_fl_gr.encode(bb.f_enc, z_fl_5d, t_phys=1)
    def _gr_fl_sx():
        u = pl_fl_gr.encode(bb.f_enc, z_fl_5d, t_phys=1)
        return pl_sx_gr.decode(bb.f_dec, u, t_phys=1)
    t_gr_fl_w21, h_gr_fl_w21 = bench_cuda(_gr_fl_w21, warmup=2, iters=6)
    t_gr_fl_sx, h_gr_fl_sx = bench_cuda(_gr_fl_sx, warmup=2, iters=6)

    res['routes_2d_1024'] = {
        'flux->wan21_pixelrt': {'ms': t_prt_fl_w21, 'peak_gb': h_prt_fl_w21},
        'flux->wan21_pureio': {'ms': t_pio_fl_w21, 'speedup_x': round(t_prt_fl_w21 / t_pio_fl_w21, 2), 'peak_gb': h_pio_fl_w21},
        'flux->wan21_fullgraft': {'ms': t_gr_fl_w21, 'speedup_x': round(t_prt_fl_w21 / t_gr_fl_w21, 2), 'peak_gb': h_gr_fl_w21},
        'flux->sdxl_pixelrt': {'ms': t_prt_fl_sx, 'peak_gb': h_prt_fl_sx},
        'flux->sdxl_pureio': {'ms': t_pio_fl_sx, 'speedup_x': round(t_prt_fl_sx / t_pio_fl_sx, 2), 'peak_gb': h_pio_fl_sx},
        'flux->sdxl_fullgraft': {'ms': t_gr_fl_sx, 'speedup_x': round(t_prt_fl_sx / t_gr_fl_sx, 2), 'peak_gb': h_gr_fl_sx},
    }
    print('  [2D 1024^2 A800]:', json.dumps(res['routes_2d_1024'], indent=2), flush=True)
    del flux_m, sdxl_m, pl_fl_pio, pl_sx_pio, pl_fl_gr, pl_sx_gr, ad_fl, ad_sx
    torch.cuda.empty_cache()

    # 3. 3D 480x832x33f Benchmark: MiniMax-H3 -> Wan 2.1 (PixelRT vs Pure-IO vs Full Graft ViT-18)
    h3_cfg = json.loads((BENCH / 'h3_config.json').read_text())
    h3_m = AutoencoderKLMiniMaxH3.from_config(h3_cfg).to(device=device, dtype=dtype).eval()
    h3_params_m = round(sum(p.numel() for p in h3_m.parameters()) / 1e6, 1)
    print(f'  MiniMax-H3 full params: {h3_params_m}M', flush=True)
    z_h3 = torch.randn(1, 24, 12, 30, 52, device=device, dtype=dtype)
    def _prt_h3_w21():
        x = h3_m.decode(z_h3).sample[:, :, :33]
        return wan21_m.encode(x).latent_dist.mean
    t_prt_h3_w21, h_prt_h3_w21 = bench_cuda(_prt_h3_w21, warmup=1, iters=4)

    ad_h3 = _SimpleAdapter(h3_m, device, dtype)
    prepare_h3_graft_vae(ad_h3, k_layers=18, trim_unused=True)
    pl_h3_pio = FMAdapterPlugin(VAE_SPECS_3D['minimax_h3'], base_dim=256, stem_dim=192, k_t=5, interface_v2=True).to(device=device).eval()
    ctx_pio = get_v4_temporal_align_ctx('minimax_h3', 'to_canon', t_phys=33, device=device, k_t=5)
    def _pio_h3_w21():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            return pl_h3_pio.encode(bb.f_enc, z_h3, t_phys=33, align_ctx=ctx_pio)
    t_pio_h3_w21, h_pio_h3_w21 = bench_cuda(_pio_h3_w21, warmup=2, iters=5)

    pl_h3_gr = FMAdapterPlugin(VAE_SPECS_3D['minimax_h3'], base_dim=256, stem_dim=192, k_t=5, graft_enc='h3_vit18_wan4x_t2').to(device=device, dtype=dtype).eval()
    pl_h3_gr.attach_graft_vae(ad_h3); pl_h3_gr.attach_anchor_vae(ad_w21)
    def _gr_h3_w21():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            return pl_h3_gr.encode(bb.f_enc, z_h3, t_phys=33)
    t_gr_h3_w21, h_gr_h3_w21 = bench_cuda(_gr_h3_w21, warmup=1, iters=4)

    res['routes_3d_480p_33f'] = {
        'h3->wan21_pixelrt': {'ms': t_prt_h3_w21, 'peak_gb': h_prt_h3_w21},
        'h3->wan21_pureio': {'ms': t_pio_h3_w21, 'speedup_x': round(t_prt_h3_w21 / t_pio_h3_w21, 2), 'peak_gb': h_pio_h3_w21},
        'h3->wan21_fullgraft': {'ms': t_gr_h3_w21, 'speedup_x': round(t_prt_h3_w21 / t_gr_h3_w21, 2), 'peak_gb': h_gr_h3_w21},
    }
    print('  [3D 480p 33f A800]:', json.dumps(res['routes_3d_480p_33f'], indent=2), flush=True)
    (BENCH / 'nvidia_a800_benchmark.json').write_text(json.dumps(res, indent=2))
    print('NVIDIA A800 BENCHMARK ALL DONE!', flush=True)

if __name__ == '__main__':
    main()
