from pathlib import Path

p = Path("/cache/zihaohe/uni_latent_backbone/scripts/train_fm_gate.py")
bak = p.with_suffix(".py.orig_backup")
if not bak.exists():
    bak.write_text(p.read_text())
src = bak.read_text()

# 1. Add _AblatedLatentLoss & loss_mode arg to load_pullback_loss_fm
old_pb = '''def load_pullback_loss_fm(vae_name: str, device: torch.device, hf_boost: float = 2.8) -> Optional[FrequencyPreconditionedPullbackLoss]:
    """
    Load exact offline 3D/2D-FFT decoder Jacobian pullback bank for `vae_name`:
      - wan21 / wan22 / cogvideox / minimax_h3 / sd21 -> pullback_bank_v6 (if present) or pullback_bank/
      - flux1 / sdxl / dcae32                         -> pullback_bank_2d/
      - hunyuan (no offline bank)                     -> None (clean fallback to channel-weighted DWT+FFT)
    """
    cands = [
        CL_ROOT / "pullback_bank_v6" / f"{vae_name}_perceptual_pb.pt",
        CL_ROOT / "pullback_bank" / f"pullback_{vae_name}.pt",
        CL_ROOT / "pullback_bank_2d" / f"pullback_2d_{vae_name}.pt",
    ]
    for p in cands:
        if p.exists():
            bank = torch.load(p, map_location="cpu", weights_only=False)
            loss_fn = FrequencyPreconditionedPullbackLoss(
                bank,
                hf_boost=hf_boost,
                w_spec_pb=1.0,
                w_hf_l1=0.45,
                w_charb_pb=0.25,
                w_amp=0.20,
                w_temp_pb=0.35,
                w_aux_rgb=0.0,
            ).to(device)
            print(f"  [PullbackBank] {vae_name:10s} <- {p.parent.name}/{p.name} (hf_boost={hf_boost})", flush=True)
            return loss_fn
    print(f"  [PullbackBank] {vae_name:10s} <- None (fallback to FastLatentLoss3D+DWT)", flush=True)
    return None'''

new_pb = '''class _AblatedLatentLoss(nn.Module):
    """Controlled W3 ablation loss: diag_only (channel gain only, no FFT/off-diag) or iso_mse (uniform MSE)."""

    def __init__(self, ch_diag: Optional[torch.Tensor], mode: str):
        super().__init__()
        self.mode = mode
        if ch_diag is not None and mode == "diag_only":
            w = ch_diag.float().clamp_min(1e-5)
            w = w / w.mean().clamp_min(1e-6)
        else:
            w = torch.ones(1, dtype=torch.float32)
        self.register_buffer("ch_w", w.view(1, -1, 1, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        diff = pred.float() - target.float()
        w = self.ch_w.to(device=diff.device, dtype=diff.dtype)
        if w.shape[1] != diff.shape[1]:
            w = torch.ones((1, diff.shape[1], 1, 1, 1), device=diff.device, dtype=diff.dtype)
        l_mse = ((diff * diff) * w).mean()
        l_ch = (torch.sqrt(diff * diff + 1e-6) * w.sqrt()).mean()
        l_t = diff.new_tensor(0.0)
        if diff.shape[2] > 1:
            dt = diff[:, :, 1:] - diff[:, :, :-1]
            l_t = (dt.abs() * w.sqrt()).mean()
        tot = l_mse + 0.25 * l_ch + 0.35 * l_t
        return tot, {"ablated_mode": self.mode}


def load_pullback_loss_fm(vae_name: str, device: torch.device, hf_boost: float = 2.8, loss_mode: str = "pullback") -> Optional[nn.Module]:
    """
    Load exact offline 3D/2D-FFT decoder Jacobian pullback bank for `vae_name` (or controlled W3 ablation loss).
    """
    cands = [
        CL_ROOT / "pullback_bank_v6" / f"{vae_name}_perceptual_pb.pt",
        CL_ROOT / "pullback_bank" / f"pullback_{vae_name}.pt",
        CL_ROOT / "pullback_bank_2d" / f"pullback_2d_{vae_name}.pt",
    ]
    for p in cands:
        if p.exists():
            bank = torch.load(p, map_location="cpu", weights_only=False)
            if loss_mode in ("diag_only", "iso_mse"):
                cd = bank.get("ch_diag", None)
                loss_fn = _AblatedLatentLoss(cd, mode=loss_mode).to(device)
                print(f"  [PullbackBank-W3-ABL] {vae_name:10s} <- {p.parent.name}/{p.name} (mode={loss_mode})", flush=True)
                return loss_fn
            loss_fn = FrequencyPreconditionedPullbackLoss(
                bank,
                hf_boost=hf_boost,
                w_spec_pb=1.0,
                w_hf_l1=0.45,
                w_charb_pb=0.25,
                w_amp=0.20,
                w_temp_pb=0.35,
                w_aux_rgb=0.0,
            ).to(device)
            print(f"  [PullbackBank] {vae_name:10s} <- {p.parent.name}/{p.name} (hf_boost={hf_boost})", flush=True)
            return loss_fn
    if loss_mode == "iso_mse":
        return _AblatedLatentLoss(None, mode="iso_mse").to(device)
    print(f"  [PullbackBank] {vae_name:10s} <- None (fallback to FastLatentLoss3D+DWT)", flush=True)
    return None'''

assert old_pb in src, "old_pb not found"
src = src.replace(old_pb, new_pb, 1)

# 2. Support --pretrained-full-ft in run_adapt_fm
old_ft = '''    if args.cold_start and args.cold_start_full:
        f_enc.train().requires_grad_(True)
        f_dec.train().requires_grad_(True)
        use_lora = False'''

new_ft = '''    if (args.cold_start and args.cold_start_full) or args.pretrained_full_ft:
        f_enc.train().requires_grad_(True)
        f_dec.train().requires_grad_(True)
        use_lora = False
        if args.pretrained_full_ft:
            print(f"[FM-Adapt:{new_vae}] W3 PRETRAINED FULL-FT ABLATION (53.98M unfrozen, no LoRA)!", flush=True)'''

assert old_ft in src, "old_ft not found"
src = src.replace(old_ft, new_ft, 1)

# 3. Pass loss_mode to load_pullback_loss_fm in run_adapt_fm
old_pb_call = '''    pb_anchor = load_pullback_loss_fm("wan21", device, hf_boost=2.8)
    pb_self = load_pullback_loss_fm(new_vae, device, hf_boost=2.8)'''

new_pb_call = '''    pb_anchor = load_pullback_loss_fm("wan21", device, hf_boost=2.8, loss_mode=args.ablate_loss_mode)
    pb_self = load_pullback_loss_fm(new_vae, device, hf_boost=2.8, loss_mode=args.ablate_loss_mode)'''

assert old_pb_call in src, "old_pb_call not found"
src = src.replace(old_pb_call, new_pb_call, 1)

# 4. Apply --ablate-phase-mode (no_prior / r1_ridge) right after Analytic Init
old_phase_hook = '''        if fit_iface and args.graft_enc == "h3_vit18_wan4x_t2" and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 4 if args.smoke else 32
            r2.update(plugin.interface.fit_h3_wan4x_ridge(t3d_ref[:n_3d_f], w3d_ref[:n_3d_f], device))
        print(f"[FM-Adapt:{new_vae}] Analytic Init (v2={args.interface_v2} graft={args.graft_enc}/{args.graft_dec}): {r2}", flush=True)'''

new_phase_hook = '''        if fit_iface and args.graft_enc == "h3_vit18_wan4x_t2" and w3d_ref is not None and t3d_ref is not None:
            n_3d_f = 4 if args.smoke else 32
            r2.update(plugin.interface.fit_h3_wan4x_ridge(t3d_ref[:n_3d_f], w3d_ref[:n_3d_f], device))
        if args.ablate_phase_mode != "r4_ridge":
            with torch.no_grad():
                if args.ablate_phase_mode == "no_prior":
                    if hasattr(plugin.interface, "lin_p_a") and hasattr(plugin.interface, "lin_p_b"):
                        for la, lb in zip(plugin.interface.lin_p_a, plugin.interface.lin_p_b):
                            nn.init.kaiming_normal_(la.weight, nonlinearity="linear")
                            nn.init.kaiming_normal_(lb.weight, nonlinearity="linear")
                            lb.weight.mul_(0.15)
                            if lb.bias is not None:
                                lb.bias.zero_()
                    if hasattr(plugin.interface, "phase_emb"):
                        plugin.interface.phase_emb.zero_()
                        plugin.interface.phase_emb.requires_grad_(False)
                    if hasattr(plugin.endpoint, "lin_t0") and hasattr(plugin.endpoint, "lin_mov"):
                        nn.init.kaiming_normal_(plugin.endpoint.lin_t0.weight, nonlinearity="linear")
                        plugin.endpoint.lin_t0.weight.mul_(0.15)
                        plugin.endpoint.lin_t0.bias.zero_()
                        nn.init.kaiming_normal_(plugin.endpoint.lin_mov.weight, nonlinearity="linear")
                        plugin.endpoint.lin_mov.weight.mul_(0.15)
                        plugin.endpoint.lin_mov.bias.zero_()
                    if hasattr(plugin.endpoint, "phase_emb"):
                        plugin.endpoint.phase_emb.zero_()
                        plugin.endpoint.phase_emb.requires_grad_(False)
                    print(f"[FM-Adapt:{new_vae}] W3 PHASE ABLATION: no_prior (random linear init + frozen zero phase_emb)!", flush=True)
                elif args.ablate_phase_mode == "r1_ridge":
                    if hasattr(plugin.interface, "lin_p_a") and hasattr(plugin.interface, "lin_p_b"):
                        # Collapse 5 phase-specific SVD highways into ONE shared phase-agnostic R=1 Ridge prior
                        w_sum = None
                        b_sum = None
                        for pid in (1, 2, 4):
                            wa = plugin.interface.lin_p_a[pid].weight[:, :, 0, 0].float()
                            wb = plugin.interface.lin_p_b[pid].weight[:, :, 0, 0].float()
                            w_full = wb @ wa
                            b_p = plugin.interface.lin_p_b[pid].bias.float()
                            w_sum = w_full if w_sum is None else (w_sum + w_full)
                            b_sum = b_p if b_sum is None else (b_sum + b_p)
                        w_avg = (w_sum / 3.0).cpu().double()
                        b_avg = (b_sum / 3.0).to(device)
                        U, S, Vh = torch.linalg.svd(w_avg, full_matrices=False)
                        for pid in range(5):
                            rk = plugin.interface.lin_p_a[pid].weight.shape[0]
                            r_use = min(rk, S.shape[0])
                            sq = S[:r_use].clamp_min(0.0).sqrt()
                            a_w = (sq[:, None] * Vh[:r_use, :]).float().to(device)
                            b_w = (U[:, :r_use] * sq[None, :]).float().to(device)
                            plugin.interface.lin_p_a[pid].weight.zero_()
                            plugin.interface.lin_p_b[pid].weight.zero_()
                            if pid == 3:
                                d1 = a_w.shape[1]
                                plugin.interface.lin_p_a[pid].weight[:r_use, :d1, 0, 0].copy_(0.5 * a_w)
                                plugin.interface.lin_p_a[pid].weight[:r_use, d1:, 0, 0].copy_(0.5 * a_w)
                            else:
                                plugin.interface.lin_p_a[pid].weight[:r_use, :, 0, 0].copy_(a_w)
                            plugin.interface.lin_p_b[pid].weight[:, :r_use, 0, 0].copy_(b_w)
                            plugin.interface.lin_p_b[pid].bias.copy_(b_avg)
                    if hasattr(plugin.interface, "phase_emb"):
                        plugin.interface.phase_emb.zero_()
                        plugin.interface.phase_emb.requires_grad_(False)
                    if hasattr(plugin.endpoint, "lin_t0") and hasattr(plugin.endpoint, "lin_mov"):
                        d1 = plugin.endpoint.lin_t0.weight.shape[1]
                        wt0 = plugin.endpoint.lin_t0.weight.float()
                        wma = plugin.endpoint.lin_mov.weight[:, :d1].float()
                        wmb = plugin.endpoint.lin_mov.weight[:, d1:].float()
                        w_pool = (wt0 + wma + wmb) / 2.0
                        b_pool = 0.5 * (plugin.endpoint.lin_t0.bias.float() + plugin.endpoint.lin_mov.bias.float())
                        plugin.endpoint.lin_t0.weight.copy_(w_pool.to(plugin.endpoint.lin_t0.weight.dtype))
                        plugin.endpoint.lin_t0.bias.copy_(b_pool.to(plugin.endpoint.lin_t0.bias.dtype))
                        plugin.endpoint.lin_mov.weight[:, :d1].copy_((0.5 * w_pool).to(plugin.endpoint.lin_mov.weight.dtype))
                        plugin.endpoint.lin_mov.weight[:, d1:].copy_((0.5 * w_pool).to(plugin.endpoint.lin_mov.weight.dtype))
                        plugin.endpoint.lin_mov.bias.copy_(b_pool.to(plugin.endpoint.lin_mov.bias.dtype))
                    if hasattr(plugin.endpoint, "phase_emb"):
                        plugin.endpoint.phase_emb.zero_()
                        plugin.endpoint.phase_emb.requires_grad_(False)
                    print(f"[FM-Adapt:{new_vae}] W3 PHASE ABLATION: r1_ridge (phase-agnostic single pooled Ridge + frozen zero phase_emb)!", flush=True)
        print(f"[FM-Adapt:{new_vae}] Analytic Init (v2={args.interface_v2} graft={args.graft_enc}/{args.graft_dec}): {r2}", flush=True)'''

assert old_phase_hook in src, "old_phase_hook not found"
src = src.replace(old_phase_hook, new_phase_hook, 1)

# 5. Save metadata + CLI flags
old_ckpt_meta = '''            "cold_start": bool(args.cold_start),
            "cold_start_full": bool(args.cold_start_full),'''

new_ckpt_meta = '''            "cold_start": bool(args.cold_start),
            "cold_start_full": bool(args.cold_start_full),
            "pretrained_full_ft": bool(args.pretrained_full_ft),
            "ablate_phase_mode": args.ablate_phase_mode,
            "ablate_loss_mode": args.ablate_loss_mode,'''

assert old_ckpt_meta in src, "old_ckpt_meta not found"
src = src.replace(old_ckpt_meta, new_ckpt_meta, 1)

old_args = '''    ap.add_argument("--cold-start", action="store_true")
    ap.add_argument("--cold-start-full", action="store_true")'''

new_args = '''    ap.add_argument("--cold-start", action="store_true")
    ap.add_argument("--cold-start-full", action="store_true")
    ap.add_argument("--pretrained-full-ft", action="store_true")
    ap.add_argument("--ablate-phase-mode", default="r4_ridge", choices=["r4_ridge", "r1_ridge", "no_prior"])
    ap.add_argument("--ablate-loss-mode", default="pullback", choices=["pullback", "diag_only", "iso_mse"])'''

assert old_args in src, "old_args not found"
src = src.replace(old_args, new_args, 1)

p.write_text(src)
print("PATCHED_OK:", len(src))
