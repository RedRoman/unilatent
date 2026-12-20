"""
Atomically merge independently refined MiniMax-H3 v8.5 Encoder (L3b) and Decoder (L4b)
checkpoints into a single unified adapter_fm_minimax_h3_ema.pt with strict key checks.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc-ckpt", required=True)
    ap.add_argument("--dec-ckpt", required=True)
    ap.add_argument("--out-ckpt", required=True)
    args = ap.parse_args()

    ck_e = torch.load(args.enc_ckpt, map_location="cpu", weights_only=False)
    ck_d = torch.load(args.dec_ckpt, map_location="cpu", weights_only=False)
    assert ck_e["vae"] == ck_d["vae"], f"VAE mismatch: {ck_e['vae']} vs {ck_d['vae']}"
    assert ck_e["lora_rank"] == ck_d["lora_rank"], f"LoRA rank mismatch: {ck_e['lora_rank']} vs {ck_d['lora_rank']}"

    merged_plugin = {}
    n_iface = n_endpt = 0
    for k, v in ck_e["plugin_state"].items():
        if k.startswith("interface."):
            merged_plugin[k] = v.clone()
            n_iface += 1
    for k, v in ck_d["plugin_state"].items():
        if k.startswith("endpoint."):
            merged_plugin[k] = v.clone()
            n_endpt += 1
    assert n_iface > 0 and n_endpt > 0, f"Empty split: iface={n_iface}, endpt={n_endpt}"

    out = dict(ck_d)
    out["graft_enc"] = ck_e["graft_enc"]
    out["graft_dec"] = ck_d["graft_dec"]
    out["plugin_state"] = merged_plugin
    out["lora_enc_state"] = {k: v.clone() for k, v in ck_e["lora_enc_state"].items()}
    out["lora_dec_state"] = {k: v.clone() for k, v in ck_d["lora_dec_state"].items()}
    out["steps"] = {"enc": ck_e.get("steps"), "dec": ck_d.get("steps")}

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".pt.partial")
    torch.save(out, tmp)
    tmp.rename(out_p)
    print(f"[MergeH3] Merged {ck_e['vae']} -> {out_p} (iface_keys={n_iface}, endpt_keys={n_endpt}, enc_lora={len(out['lora_enc_state'])}, dec_lora={len(out['lora_dec_state'])})", flush=True)


if __name__ == "__main__":
    main()
