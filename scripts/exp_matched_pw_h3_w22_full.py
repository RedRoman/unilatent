import copy, gc, json, math, random, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu

REPO_ROOT = Path("/cache/zihaohe/uni_latent_backbone")
CL_ROOT = Path("/cache/zihaohe/cross_latent_icml27")
for p in [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(CL_ROOT / "src"), str(CL_ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from cross_latent.cmuon import HybridCMuonAdamW
from cross_latent.losses_v7 import MultiScaleLaplacianLoss
from cross_latent.losses_v9 import DISTSStyleLossV9
from eval_fm_v8_parity_suite import clear_npu
from train_fm_gate import EMAHelper, cosine_lr, load_fm_foundation, set_seed
from unilatent.data_3d import (
    FastLatentLoss3D,
    compute_video_metrics,
    decode_video_latents_bs1,
    load_3d_vae_decoder,
    load_channel_weights_3d,
    load_video_cache,
)
from unilatent.model_fm import (
    BlurPoolDown2dV4,
    BoundedSlidingTemporalAttnV4,
    _AliasFreeSTBlock3DFM,
    _best_gn_fm,
    _h3_exact_phase_schedule,
    d_h3_vit_trunk_chunks,
    e_wan22_split_at_8x_t2,
    e_wan22_trunk_from_8x_t2,
    prepare_h3_graft_vae,
)

class MatchedDirectPairwiseH3ToW22(nn.Module):
    """
    100% Matched-Recipe Direct O(N^2) Pairwise Upper Bound: MiniMax-H3 -> Wan 2.2 (ZERO Wan 2.1 Anchor!).
    Uses the EXACT same frozen H3 ViT-18 trunk (1,389M), 5-phase balanced-SVD Ridge warm-start (fit directly
    to Wan 2.2 8x_t2 encoder features), full trainable FMFoundationBackbone.f_enc (26.99M) + 3D Graft U-Net
    with BoundedSlidingTemporalAttnV4, and frozen differentiable E_Wan2.2@8x_t2 tail!
    """
    def __init__(self, f_enc_backbone: nn.Module, vit_ch=2048, f8_ch=320, base_dim=256, dim0=224, dim1=320, rank_s=256, rank_p3=320):
        super().__init__()
        self.vit_ch = vit_ch
        self.f8_ch = f8_ch
        self.f_pack_ch = f8_ch * 4  # 1280 (pixel_unshuffle(2) from 8x -> 16x)
        self.rank_s = rank_s
        self.rank_p3 = rank_p3
        self.k_layers = 18

        self.register_buffer("vit_mean_g", torch.zeros(1, vit_ch, 1, 1))
        self.register_buffer("vit_std_g", torch.ones(1, vit_ch, 1, 1))
        for pid in range(5):
            din = vit_ch * 2 if pid == 3 else vit_ch
            self.register_buffer(f"vit_mean_p{pid}", torch.zeros(1, din, 1, 1))
            self.register_buffer(f"vit_std_p{pid}", torch.ones(1, din, 1, 1))
        self.register_buffer("f_out_std_0", torch.ones(1, f8_ch, 1, 1, 1))
        self.register_buffer("f_out_std_m", torch.ones(1, f8_ch, 1, 1, 1))

        self.lin_p_a = nn.ModuleList()
        self.lin_p_b = nn.ModuleList()
        for pid in range(5):
            din = vit_ch * 2 if pid == 3 else vit_ch
            rk = rank_p3 if pid == 3 else rank_s
            self.lin_p_a.append(nn.Conv2d(din, rk, 1, bias=False))
            self.lin_p_b.append(nn.Conv2d(rk, self.f_pack_ch, 1, bias=True))

        self.vit_ctx_in = nn.Sequential(nn.Conv2d(vit_ch, 128, 1), nn.GroupNorm(8, 128), nn.SiLU())
        self.vit_ctx_proj = nn.Conv2d(256, dim1, 1)
        self.vit_ctx_gate = nn.Parameter(torch.zeros(1, dim1, 1, 1))

        # Full trainable 26.99M FMFoundationBackbone.f_enc operating at 8x!
        self.f_enc = copy.deepcopy(f_enc_backbone)
        for p in self.f_enc.parameters():
            p.requires_grad_(True)
        self.to_bb = nn.Conv2d(f8_ch, base_dim, 1)
        self.u_stub = nn.Conv2d(base_dim, 16, 1)
        nn.init.zeros_(self.u_stub.weight); nn.init.zeros_(self.u_stub.bias)

        g0, g1 = _best_gn_fm(dim0), _best_gn_fm(dim1)
        self.stem = nn.Sequential(
            nn.Conv2d(f8_ch, dim0, 3, padding=1, padding_mode="reflect"), nn.GroupNorm(g0, dim0), nn.SiLU(),
            nn.Conv2d(dim0, dim0, 3, padding=1, padding_mode="reflect"), nn.GroupNorm(g0, dim0), nn.SiLU(),
        )
        self.phase_emb = nn.Parameter(torch.zeros(5, dim0))
        self.enc0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.bb_proj = nn.Conv2d(base_dim, dim0, 1)
        self.bb_gate = nn.Parameter(torch.zeros(1, dim0, 1, 1))
        self.down1 = BlurPoolDown2dV4(dim0, dim1)
        self.bot1 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim1, use_ffn=True, use_se=True) for _ in range(3)])
        self.bot_t_attn = BoundedSlidingTemporalAttnV4(dim1, num_heads=8, win_t=4)
        self.up0 = nn.Conv2d(dim1, dim0, 3, padding=1, padding_mode="reflect")
        self.fuse0 = nn.Sequential(nn.Conv2d(dim0 * 2, dim0, 1), nn.GroupNorm(g0, dim0), nn.SiLU())
        self.dec0 = nn.ModuleList([_AliasFreeSTBlock3DFM(dim0, use_ffn=False, use_se=(i == 1)) for i in range(2)])
        self.head = nn.Sequential(
            nn.GroupNorm(g0, dim0), nn.SiLU(),
            nn.Conv2d(dim0, f8_ch, 3, padding=1, padding_mode="reflect"),
            nn.GroupNorm(_best_gn_fm(f8_ch), f8_ch), nn.SiLU(),
            nn.Conv2d(f8_ch, f8_ch, 1),
        )
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    @torch.no_grad()
    def fit_direct_ridge(self, h3_ad, w22_ad, z_h3_3d, z_w22_3d, device):
        n = min(z_h3_3d.shape[0], z_w22_3d.shape[0])
        toks_l, f8_l = [], []
        for i0 in range(0, n, 2):
            zb = z_h3_3d[i0:i0+2].to(device=device, dtype=torch.bfloat16)
            toks_l.append(d_h3_vit_trunk_chunks(h3_ad, zb, k_layers=self.k_layers, t_phys=33).float().cpu())
            for j in range(i0, min(i0 + 2, n)):
                xr = w22_ad.decode_raw(z_w22_3d[j:j+1].to(device=device, dtype=w22_ad.dtype))[:, :, :33].clamp(-1.0, 1.0)
                f8j, _ = e_wan22_split_at_8x_t2(w22_ad, xr)
                f8_l.append(f8j.float().cpu())
        t_toks = torch.cat(toks_l, dim=0) # [N, 2048, 10, H16, W16]
        f8w = torch.cat(f8_l, dim=0)      # [N, 320, 17, H8, W8]
        b, c, tm, h8, w8 = f8w.shape
        y_pack = F.pixel_unshuffle(f8w.permute(0, 2, 1, 3, 4).reshape(b * tm, c, h8, w8), 2).reshape(b, tm, c * 4, h8 // 2, w8 // 2).permute(0, 2, 1, 3, 4).contiguous()

        self.vit_mean_g.copy_(t_toks.mean(dim=(0, 2, 3, 4)).view(1, self.vit_ch, 1, 1).to(device))
        self.vit_std_g.copy_(t_toks.std(dim=(0, 2, 3, 4)).clamp_min(1e-5).view(1, self.vit_ch, 1, 1).to(device))
        self.f_out_std_0.copy_(f8w[:, :, :1].std(dim=(0, 2, 3, 4)).clamp_min(1e-4).view(1, self.f8_ch, 1, 1, 1).to(device))
        self.f_out_std_m.copy_(f8w[:, :, 1:].std(dim=(0, 2, 3, 4)).clamp_min(1e-4).view(1, self.f8_ch, 1, 1, 1).to(device))

        sched = _h3_exact_phase_schedule(33, t_toks.shape[2])
        by_phase = {p: [] for p in range(5)}
        for s, (pid, ta, tb) in enumerate(sched):
            by_phase[pid].append((s, ta, tb))

        r2s = {}
        for pid in range(5):
            items = by_phase[pid]
            din = self.vit_ch * 2 if pid == 3 else self.vit_ch
            rk = self.rank_p3 if pid == 3 else self.rank_s
            s1 = torch.zeros(din, dtype=torch.float64, device=device)
            s2 = torch.zeros(din, dtype=torch.float64, device=device)
            cnt = 0.0
            for s, ta, tb in items:
                xf = (torch.cat([t_toks[:, :, ta], t_toks[:, :, tb]], dim=1) if pid == 3 else t_toks[:, :, ta]).to(device)
                s1 += xf.sum(dim=(0, 2, 3)).double()
                s2 += (xf * xf).sum(dim=(0, 2, 3)).double()
                cnt += xf.shape[0] * xf.shape[2] * xf.shape[3]
            mu = (s1 / max(cnt, 1.0)).float()
            sd = (s2 / max(cnt, 1.0) - (s1 / max(cnt, 1.0)) ** 2).clamp_min(1e-6).sqrt().float()
            getattr(self, f"vit_mean_p{pid}").copy_(mu.view(1, din, 1, 1))
            getattr(self, f"vit_std_p{pid}").copy_(sd.view(1, din, 1, 1))

            xtx = torch.zeros((din + 1, din + 1), dtype=torch.float32, device=device)
            xty = torch.zeros((din + 1, self.f_pack_ch), dtype=torch.float32, device=device)
            c_fit = 0.0
            for s, ta, tb in items:
                xf = (torch.cat([t_toks[:, :, ta], t_toks[:, :, tb]], dim=1) if pid == 3 else t_toks[:, :, ta]).to(device)
                xf = ((xf - mu.view(1, din, 1, 1)) / sd.view(1, din, 1, 1)).permute(0, 2, 3, 1).reshape(-1, din)
                yf = y_pack[:, :, s].to(device).permute(0, 2, 3, 1).reshape(-1, self.f_pack_ch)
                x1 = torch.cat([xf, torch.ones(xf.shape[0], 1, device=device)], dim=1)
                xtx += x1.T @ x1
                xty += x1.T @ yf
                c_fit += xf.shape[0]
            reg = torch.full((din + 1,), float(1e-2 * c_fit / 100.0), dtype=torch.float64, device="cpu")
            reg[-1] = 1e-6
            A_mat = (xtx.cpu().to(torch.float64) + torch.diag(reg.cpu().to(torch.float64))).contiguous()
            B_mat = xty.cpu().to(torch.float64).contiguous()
            W_full = torch.linalg.solve(A_mat, B_mat)
            W, bias = W_full[:-1].float(), W_full[-1].float() # [din, f_pack_ch]
            U, S, Vh = torch.linalg.svd(W.T, full_matrices=False) # [f_pack_ch, din]
            sr = S[:rk].clamp_min(1e-8).sqrt()
            B_w = (U[:, :rk] * sr[None, :]).to(device)        # [f_pack_ch, rk]
            A_w = (sr[:, None] * Vh[:rk, :]).to(device)       # [rk, din]
            self.lin_p_a[pid].weight.copy_(A_w[:, :, None, None])
            self.lin_p_b[pid].weight.copy_(B_w[:, :, None, None])
            self.lin_p_b[pid].bias.copy_(bias.to(device))
            # Check fit R2 on last slot
            pred_s = (x1[:, :-1] @ (A_w.T @ B_w.T)) + bias.to(device)
            r2 = 1.0 - ((pred_s - yf) ** 2).mean() / yf.var().clamp_min(1e-6)
            r2s[f"p{pid}"] = round(float(r2.item()), 4)
        return r2s

    def forward(self, h3_ad, w22_ad, z_h3, t_phys=33):
        with torch.no_grad():
            t_toks = d_h3_vit_trunk_chunks(h3_ad, z_h3, k_layers=self.k_layers, t_phys=t_phys).to(z_h3.dtype)
        b, _, t_tok, h16, w16 = t_toks.shape
        sched = _h3_exact_phase_schedule(t_phys, t_tok)
        t_mid = len(sched)

        f8_lin_l, ctx_l, pids = [], [], []
        tg = (t_toks - self.vit_mean_g.unsqueeze(2).to(t_toks.dtype)) / self.vit_std_g.unsqueeze(2).to(t_toks.dtype)
        ctx_all = self.vit_ctx_in(tg.permute(0, 2, 1, 3, 4).reshape(b * t_tok, self.vit_ch, h16, w16)).reshape(b, t_tok, 128, h16, w16)
        for s, (pid, ta, tb) in enumerate(sched):
            xf = torch.cat([t_toks[:, :, ta], t_toks[:, :, tb]], dim=1) if pid == 3 else t_toks[:, :, ta]
            mu = getattr(self, f"vit_mean_p{pid}").to(xf.dtype)
            sd = getattr(self, f"vit_std_p{pid}").to(xf.dtype)
            xn = (xf - mu) / sd
            yp = self.lin_p_b[pid](self.lin_p_a[pid](xn))
            f8_lin_l.append(F.pixel_shuffle(yp, 2))
            ctx_l.append(torch.cat([ctx_all[:, ta], ctx_all[:, tb]], dim=1))
            pids.append(pid)
        f8_lin = torch.stack(f8_lin_l, dim=2) # [B, 320, T_mid, H8, W8]
        ctx_5d = torch.stack(ctx_l, dim=2)    # [B, 256, T_mid, H16, W16]
        h8, w8 = f8_lin.shape[-2], f8_lin.shape[-1]

        # Run full 26.99M FMFoundationBackbone.f_enc at 8x temporal stride (every 2nd t_mid -> T_u)!
        f8_tu = f8_lin[:, :, ::2] # [B, 320, T_u, H8, W8]
        t_u = f8_tu.shape[2]
        h_bb_in = self.to_bb(f8_tu.permute(0, 2, 1, 3, 4).reshape(b * t_u, self.f8_ch, h8, w8)).reshape(b, t_u, -1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        u_stub = self.u_stub(h_bb_in.permute(0, 2, 1, 3, 4).reshape(b * t_u, -1, h8, w8)).reshape(b, t_u, 16, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        h_bb_out, _ = self.f_enc(torch.cat([h_bb_in, u_stub], dim=1), return_aux=False) # [B, 256, T_u, H8, W8]
        # Repeat/interp back to T_mid (aligned with t=0, 1..T_mid-1)
        if t_mid > 1:
            h_bb_up = F.interpolate(h_bb_out.float(), size=(t_mid, h8, w8), mode="trilinear", align_corners=True).to(f8_lin.dtype)
        else:
            h_bb_up = h_bb_out

        # 3D Graft U-Net refinement at 8x -> 16x -> 8x
        x0 = self.stem(f8_lin.permute(0, 2, 1, 3, 4).reshape(b * t_mid, self.f8_ch, h8, w8)).reshape(b, t_mid, -1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        pe = self.phase_emb[torch.tensor(pids, device=x0.device)].T[None, :, :, None, None].to(x0.dtype)
        x0 = x0 + pe
        bb_feat = self.bb_proj(h_bb_up.permute(0, 2, 1, 3, 4).reshape(b * t_mid, -1, h8, w8)).reshape(b, t_mid, -1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        x0 = x0 + self.bb_gate.unsqueeze(2).to(x0.dtype) * bb_feat
        for blk in self.enc0:
            x0 = blk(x0)
        s0 = x0
        x1 = self.down1(x0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, -1, h8, w8)).reshape(b, t_mid, -1, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        c1 = self.vit_ctx_proj(ctx_5d.permute(0, 2, 1, 3, 4).reshape(b * t_mid, 256, h16, w16)).reshape(b, t_mid, -1, h16, w16).permute(0, 2, 1, 3, 4).contiguous()
        x1 = x1 + self.vit_ctx_gate.unsqueeze(2).to(x1.dtype) * c1
        for blk in self.bot1:
            x1 = blk(x1)
        x1 = self.bot_t_attn(x1)
        u0 = F.interpolate(x1.permute(0, 2, 1, 3, 4).reshape(b * t_mid, -1, h16, w16), size=(h8, w8), mode="bilinear", align_corners=False)
        u0 = self.up0(u0).reshape(b, t_mid, -1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        x0 = self.fuse0(torch.cat([u0, s0], dim=1).permute(0, 2, 1, 3, 4).reshape(b * t_mid, -1, h8, w8)).reshape(b, t_mid, -1, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        for blk in self.dec0:
            x0 = blk(x0)
        df8 = self.head(x0.permute(0, 2, 1, 3, 4).reshape(b * t_mid, -1, h8, w8)).reshape(b, t_mid, self.f8_ch, h8, w8).permute(0, 2, 1, 3, 4).contiguous()
        std_f = self.f_out_std_0 if t_mid <= 1 else torch.cat([self.f_out_std_0, self.f_out_std_m.expand(-1, -1, t_mid - 1, -1, -1)], dim=2)
        f8_pred = f8_lin + df8 * std_f.to(df8.dtype)
        z_w22_pred = e_wan22_trunk_from_8x_t2(w22_ad, f8_pred)
        return z_w22_pred

def eval_model(model, h3_ad, w22_ad, c_hr, c_long, val_h3, val_w22, lp_alex, device, tag):
    model.eval()
    res = {}
    with torch.no_grad():
        # 1. 12-clip 480p OOD-HR
        gt3 = c_hr["pixels"].float()[:, :, :33]
        ps, lps, tps, sss = [], [], [], []
        for i in range(gt3.shape[0]):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                zp = model(h3_ad, w22_ad, c_hr["minimax_h3"][i:i+1].to(device, dtype=torch.bfloat16), t_phys=33)
            rec = decode_video_latents_bs1(w22_ad, zp.float().cpu(), t_phys=33)[:, :, :33]
            m = compute_video_metrics(rec, gt3[i:i+1], lp_alex)
            ps.append(m["psnr"]); lps.append(m["lpips"]); tps.append(m["tpsnr"]); sss.append(m["ssim"])
        res["hr_480p_12clip"] = {
            "psnr": round(float(np.mean(ps)), 3), "psnr_std": round(float(np.std(ps)), 3),
            "ssim": round(float(np.mean(sss)), 4), "tpsnr": round(float(np.mean(tps)), 3),
            "lpips": round(float(np.mean(lps)), 4), "per_clip_psnr": [round(x, 3) for x in ps],
        }
        # 2. 12-clip 65f OOD-Long
        gt65 = c_long["pixels"].float()[:, :, :65]
        ps65, lp65, tp65 = [], [], []
        for i in range(gt65.shape[0]):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                zp = model(h3_ad, w22_ad, c_long["minimax_h3"][i:i+1].to(device, dtype=torch.bfloat16), t_phys=65)
            rec = decode_video_latents_bs1(w22_ad, zp.float().cpu(), t_phys=65)[:, :, :65]
            m = compute_video_metrics(rec, gt65[i:i+1], lp_alex)
            ps65.append(m["psnr"]); lp65.append(m["lpips"]); tp65.append(m["tpsnr"])
        res["long_65f_12clip"] = {
            "psnr": round(float(np.mean(ps65)), 3), "tpsnr": round(float(np.mean(tp65)), 3), "lpips": round(float(np.mean(lp65)), 4),
        }
        # 3. 16-clip Mixkit val480 (Oracle-referenced)
        ps16, lp16 = [], []
        for i in range(val_h3.shape[0]):
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                zp = model(h3_ad, w22_ad, val_h3[i:i+1].to(device, dtype=torch.bfloat16), t_phys=33)
            rec = decode_video_latents_bs1(w22_ad, zp.float().cpu(), t_phys=33)[:, :, :33]
            ora = decode_video_latents_bs1(w22_ad, val_w22[i:i+1], t_phys=33)[:, :, :33]
            m = compute_video_metrics(rec, ora, lp_alex)
            ps16.append(m["psnr"]); lp16.append(m["lpips"])
        res["val480_16clip_vs_oracle"] = {"ora_psnr": round(float(np.mean(ps16)), 3), "ora_lpips": round(float(np.mean(lp16)), 4)}
    print(f"  [Matched-PW H3->W22 {tag}] 480p={res['hr_480p_12clip']['psnr']:.2f}dB (LP {res['hr_480p_12clip']['lpips']:.4f}, tP {res['hr_480p_12clip']['tpsnr']:.2f}) | 65f={res['long_65f_12clip']['psnr']:.2f}dB | val16_Ora={res['val480_16clip_vs_oracle']['ora_psnr']:.2f}dB", flush=True)
    model.train()
    return res

def main():
    set_seed(2027)
    device = torch.device("npu:0")
    out_dir = REPO_ROOT / "runs/r2_ac_hardening"
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone, _, _ = load_fm_foundation(REPO_ROOT / "runs/fm_backbone", device)
    h3_ad = load_3d_vae_decoder("minimax_h3", device=device, dtype=torch.bfloat16)
    prepare_h3_graft_vae(h3_ad, k_layers=18, trim_unused=True)
    w22_ad = load_3d_vae_decoder("wan22", device=device, dtype=torch.bfloat16)
    w22_ad.model.requires_grad_(False).eval()
    if getattr(w22_ad.model, "_supports_gradient_checkpointing", False):
        w22_ad.model.enable_gradient_checkpointing()

    model = MatchedDirectPairwiseH3ToW22(backbone.f_enc).to(device)
    del backbone; clear_npu()
    n_train_m = round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 2)
    print(f"[Matched-PW Direct H3->W22] Trainable params = {n_train_m}M (ZERO Wan 2.1 anchor!)", flush=True)

    # Load paired (H3, Wan2.2) video shards directly from v8 (6 shards of tr256 + 6 shards of tr384)
    vd = CL_ROOT / "data_cache_v8/vid"
    z_h3_256, z_w22_256, z_h3_384, z_w22_384 = [], [], [], []
    for s in range(6):
        z_h3_256.append(torch.load(vd / f"tr256_minimax_h3_s{s:02d}.pt", map_location="cpu", weights_only=False))
        z_w22_256.append(torch.load(vd / f"tr256_wan22_s{s:02d}.pt", map_location="cpu", weights_only=False))
        z_h3_384.append(torch.load(vd / f"tr384_minimax_h3_s{s:02d}.pt", map_location="cpu", weights_only=False))
        z_w22_384.append(torch.load(vd / f"tr384_wan22_s{s:02d}.pt", map_location="cpu", weights_only=False))
    z_h3_256, z_w22_256 = torch.cat(z_h3_256, 0), torch.cat(z_w22_256, 0)
    z_h3_384, z_w22_384 = torch.cat(z_h3_384, 0), torch.cat(z_w22_384, 0)
    print(f"  Paired training data: 256^2={z_h3_256.shape[0]} clips, 384x640={z_h3_384.shape[0]} clips", flush=True)

    # Step-0 Exact 5-Phase Balanced-SVD Ridge fit directly on (H3 -> Wan 2.2)!
    r2_fit = model.fit_direct_ridge(h3_ad, w22_ad, z_h3_256[:48], z_w22_256[:48], device)
    print(f"  [Step-0 Direct H3->W22 5-Phase SVD Ridge] R2 = {r2_fit}", flush=True)

    # Eval sets
    c_hr = load_video_cache(["minimax_h3", "wan22"], split="ood_hr", load_pixels=True)
    c_long = load_video_cache(["minimax_h3", "wan22"], split="ood_long", load_pixels=True)
    val_h3 = torch.load(vd / "val480_minimax_h3.pt", map_location="cpu", weights_only=False)
    val_w22 = torch.load(vd / "val480_wan22.pt", map_location="cpu", weights_only=False)

    lp_alex = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    dists_fn = DISTSStyleLossV9(w_tex=1.0, w_struct=1.0, w_feat=0.35).to(device)
    lap_fn = MultiScaleLaplacianLoss(w_energy=0.45).to(device)
    lat_loss = FastLatentLoss3D(w_charb=1.0, w_fft=0.45, w_grad=0.35, w_tgrad=0.55)
    ch_w = load_channel_weights_3d("wan22", device).view(1, 48, 1, 1, 1)
    w22_std = z_w22_256[:128].float().std(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-3).to(device)

    muon_p, adam_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if p.ndim >= 2 and "norm" not in n.lower() and "lin_p_" not in n:
            muon_p.append(p)
        else:
            adam_p.append(p)
    opt = HybridCMuonAdamW(
        [{"params": muon_p, "lr": 1.6e-4, "use_cmuon": True}, {"params": adam_p, "lr": 1.6e-4, "use_cmuon": False}],
        weight_decay=1e-4,
    )
    ema = EMAHelper(model, decay=0.995)

    S1, S2 = 2000, 800
    TOT = S1 + S2
    results = {"trainable_params_m": n_train_m, "ridge_r2": r2_fit, "evals": {}}
    t0 = time.time()

    # Step-0 eval
    results["evals"]["step_0000_ridge"] = eval_model(model, h3_ad, w22_ad, c_hr, c_long, val_h3, val_w22, lp_alex, device, "step=0")

    for step in range(1, TOT + 1):
        in_s2 = step > S1
        lr_now = cosine_lr(step - 1, S1, 80, 1.6e-4, 2.0e-5) if not in_s2 else cosine_lr(step - S1 - 1, S2, 60, 2.0e-5, 4.0e-6)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        for _ in range(2):  # grad_accum=2 matching UniLatent
            use_384 = (random.random() < 0.45) and (not in_s2)
            zh_pool, zw_pool = (z_h3_384, z_w22_384) if use_384 else (z_h3_256, z_w22_256)
            idx = random.randint(0, zh_pool.shape[0] - 1)
            zh = zh_pool[idx:idx+1].to(device, dtype=torch.bfloat16)
            zw = zw_pool[idx:idx+1].to(device, dtype=torch.bfloat16)
            with torch.amp.autocast("npu", dtype=torch.bfloat16):
                zp = model(h3_ad, w22_ad, zh, t_phys=33)
                # Weighted latent + FFT + boundary/f01 boosts + DiT-norm outlier guard
                diff_n = (zp.float() - zw.float()) / w22_std
                l_lat = lat_loss(zp.float(), zw.float(), ch_w)
                l_t0 = (diff_n[:, :, :2].abs().mean()) * 0.45
                l_dit = F.relu(diff_n.abs() - 0.08).pow(2).mean() * 1.5
                loss = l_lat + l_t0 + l_dit
                if in_s2:
                    # Stage-2 real frozen Wan 2.2 decoder perceptual polish (4 random frames for memory safety)
                    x_pred = w22_ad.decode_grad(zp)[:, :, :33].clamp(-1.0, 1.0)
                    with torch.no_grad():
                        x_gt = w22_ad.decode_raw(zw)[:, :, :33].clamp(-1.0, 1.0)
                    fids = sorted(random.sample(range(33), 6))
                    xp_f = x_pred[:, :, fids].permute(0, 2, 1, 3, 4).reshape(-1, 3, x_pred.shape[-2], x_pred.shape[-1])
                    xg_f = x_gt[:, :, fids].permute(0, 2, 1, 3, 4).reshape(-1, 3, x_gt.shape[-2], x_gt.shape[-1])
                    l_lp = lp_alex(xp_f.float(), xg_f.float()).mean()
                    l_ds = dists_fn(xp_f.float(), xg_f.float())
                    l_lap = lap_fn(xp_f.float(), xg_f.float())
                    loss = 1.0 * loss + 0.15 * (l_lp + 0.35 * l_ds + 0.30 * l_lap)
            (loss / 2.0).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        ema.update(model)

        if step % 200 == 0:
            print(f"  [Matched-PW step {step:4d}/{TOT} ({S2 if in_s2 else S1})] loss={loss.item():.4f} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

        if step in (1200, S1, S1 + 400, TOT):
            # Evaluate EMA weights
            bak = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema.state_dict())
            results["evals"][f"step_{step:04d}"] = eval_model(model, h3_ad, w22_ad, c_hr, c_long, val_h3, val_w22, lp_alex, device, f"step={step}")
            model.load_state_dict(bak)
            del bak

    results["wall_min"] = round((time.time() - t0) / 60.0, 2)
    (out_dir / "matched_pw_h3_w22_full2800.json").write_text(json.dumps(results, indent=2))
    print("MATCHED DIRECT PW H3->W22 ALL DONE!", flush=True)

if __name__ == "__main__":
    main()
