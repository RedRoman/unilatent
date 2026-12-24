import torch
import torch.nn.functional as F
from transformers import CLIPConfig, CLIPModel, CLIPTextConfig, CLIPTokenizer, CLIPVisionConfig

OPENCLIP_BIN = "/home/ma-user/.cache/huggingface/hub/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/snapshots/1c2b8495b28150b8a4922ee1c8edee224c284c0c/open_clip_pytorch_model.bin"
TOKENIZER_DIR = "/cache/zihaohe/cross_latent_icml27/models_sdxl_base/tokenizer_2"

def _convert_openclip_to_hf(sd):
    out = {}
    out["logit_scale"] = sd["logit_scale"]
    out["visual_projection.weight"] = sd["visual.proj"].T.contiguous()
    out["text_projection.weight"] = sd["text_projection"].T.contiguous()

    out["vision_model.embeddings.class_embedding"] = sd["visual.class_embedding"]
    out["vision_model.embeddings.patch_embedding.weight"] = sd["visual.conv1.weight"]
    out["vision_model.embeddings.position_embedding.weight"] = sd["visual.positional_embedding"]
    out["vision_model.pre_layrnorm.weight"] = sd["visual.ln_pre.weight"]
    out["vision_model.pre_layrnorm.bias"] = sd["visual.ln_pre.bias"]
    out["vision_model.post_layernorm.weight"] = sd["visual.ln_post.weight"]
    out["vision_model.post_layernorm.bias"] = sd["visual.ln_post.bias"]

    for i in range(32):
        p = f"visual.transformer.resblocks.{i}"
        q = f"vision_model.encoder.layers.{i}"
        wq, wk, wv = sd[f"{p}.attn.in_proj_weight"].chunk(3, dim=0)
        bq, bk, bv = sd[f"{p}.attn.in_proj_bias"].chunk(3, dim=0)
        out[f"{q}.self_attn.q_proj.weight"] = wq.contiguous()
        out[f"{q}.self_attn.k_proj.weight"] = wk.contiguous()
        out[f"{q}.self_attn.v_proj.weight"] = wv.contiguous()
        out[f"{q}.self_attn.q_proj.bias"] = bq.contiguous()
        out[f"{q}.self_attn.k_proj.bias"] = bk.contiguous()
        out[f"{q}.self_attn.v_proj.bias"] = bv.contiguous()
        out[f"{q}.self_attn.out_proj.weight"] = sd[f"{p}.attn.out_proj.weight"]
        out[f"{q}.self_attn.out_proj.bias"] = sd[f"{p}.attn.out_proj.bias"]
        out[f"{q}.layer_norm1.weight"] = sd[f"{p}.ln_1.weight"]
        out[f"{q}.layer_norm1.bias"] = sd[f"{p}.ln_1.bias"]
        out[f"{q}.layer_norm2.weight"] = sd[f"{p}.ln_2.weight"]
        out[f"{q}.layer_norm2.bias"] = sd[f"{p}.ln_2.bias"]
        out[f"{q}.mlp.fc1.weight"] = sd[f"{p}.mlp.c_fc.weight"]
        out[f"{q}.mlp.fc1.bias"] = sd[f"{p}.mlp.c_fc.bias"]
        out[f"{q}.mlp.fc2.weight"] = sd[f"{p}.mlp.c_proj.weight"]
        out[f"{q}.mlp.fc2.bias"] = sd[f"{p}.mlp.c_proj.bias"]

    out["text_model.embeddings.token_embedding.weight"] = sd["token_embedding.weight"]
    out["text_model.embeddings.position_embedding.weight"] = sd["positional_embedding"]
    out["text_model.final_layer_norm.weight"] = sd["ln_final.weight"]
    out["text_model.final_layer_norm.bias"] = sd["ln_final.bias"]

    for i in range(24):
        p = f"transformer.resblocks.{i}"
        q = f"text_model.encoder.layers.{i}"
        wq, wk, wv = sd[f"{p}.attn.in_proj_weight"].chunk(3, dim=0)
        bq, bk, bv = sd[f"{p}.attn.in_proj_bias"].chunk(3, dim=0)
        out[f"{q}.self_attn.q_proj.weight"] = wq.contiguous()
        out[f"{q}.self_attn.k_proj.weight"] = wk.contiguous()
        out[f"{q}.self_attn.v_proj.weight"] = wv.contiguous()
        out[f"{q}.self_attn.q_proj.bias"] = bq.contiguous()
        out[f"{q}.self_attn.k_proj.bias"] = bk.contiguous()
        out[f"{q}.self_attn.v_proj.bias"] = bv.contiguous()
        out[f"{q}.self_attn.out_proj.weight"] = sd[f"{p}.attn.out_proj.weight"]
        out[f"{q}.self_attn.out_proj.bias"] = sd[f"{p}.attn.out_proj.bias"]
        out[f"{q}.layer_norm1.weight"] = sd[f"{p}.ln_1.weight"]
        out[f"{q}.layer_norm1.bias"] = sd[f"{p}.ln_1.bias"]
        out[f"{q}.layer_norm2.weight"] = sd[f"{p}.ln_2.weight"]
        out[f"{q}.layer_norm2.bias"] = sd[f"{p}.ln_2.bias"]
        out[f"{q}.mlp.fc1.weight"] = sd[f"{p}.mlp.c_fc.weight"]
        out[f"{q}.mlp.fc1.bias"] = sd[f"{p}.mlp.c_fc.bias"]
        out[f"{q}.mlp.fc2.weight"] = sd[f"{p}.mlp.c_proj.weight"]
        out[f"{q}.mlp.fc2.bias"] = sd[f"{p}.mlp.c_proj.bias"]
    return out

class OpenCLIPViTH14Scorer:
    def __init__(self, device):
        self.device = device
        vcfg = CLIPVisionConfig(
            hidden_size=1280, intermediate_size=5120, projection_dim=1024,
            num_hidden_layers=32, num_attention_heads=16, num_channels=3,
            image_size=224, patch_size=14, hidden_act="gelu", layer_norm_eps=1e-5,
        )
        tcfg = CLIPTextConfig(
            vocab_size=49408, hidden_size=1024, intermediate_size=4096, projection_dim=1024,
            num_hidden_layers=24, num_attention_heads=16, max_position_embeddings=77,
            hidden_act="gelu", layer_norm_eps=1e-5, eos_token_id=49407, pad_token_id=0,
        )
        cfg = CLIPConfig(text_config=tcfg.to_dict(), vision_config=vcfg.to_dict(), projection_dim=1024)
        self.model = CLIPModel(cfg)
        raw_sd = torch.load(OPENCLIP_BIN, map_location="cpu", weights_only=True)
        hf_sd = _convert_openclip_to_hf(raw_sd)
        missing, unexpected = self.model.load_state_dict(hf_sd, strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        assert not missing and not unexpected, f"CLIP load mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
        self.model = self.model.to(device).eval().requires_grad_(False)
        self.tokenizer = CLIPTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_images_tensor(self, imgs_neg1_1):
        x = (imgs_neg1_1.to(self.device, dtype=torch.float32).clamp(-1.0, 1.0) + 1.0) * 0.5
        _, _, h, w = x.shape
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        x = x[:, :, y0:y0+s, x0:x0+s]
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        x = (x - self.mean) / self.std
        fe = self.model.get_image_features(pixel_values=x)
        if not isinstance(fe, torch.Tensor):
            fe = fe.pooler_output
        return F.normalize(fe.float(), dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts):
        inp = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        fe = self.model.get_text_features(**inp)
        if not isinstance(fe, torch.Tensor):
            fe = fe.pooler_output
        return F.normalize(fe.float(), dim=-1)
