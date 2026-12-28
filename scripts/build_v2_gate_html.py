"""Build a crisp local HTML V1 vs V2.0 vs V2.1 Visual Quality Gate Dashboard (with 1:1 pixel zoom & MP4s)."""
from __future__ import annotations

import argparse
from pathlib import Path


def build_v2_gate_html(
    v2_dir: Path,
    v1_dir: Path,
    title_tag: str = "UniLatent-V3",
    prev_v2_dir: Path | None = None,
    subtitle: str = "固定原生 8x Wan 2.1 16ch 锚点 + Flat Isotropic Pre-Norm 主干 + 2D Haar DWT",
    prev_label: str = "上一版对照",
) -> None:
    parts = [
        f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>{title_tag} Visual Quality Gate — Side-by-Side Inspection</title>
<style>
  body {{ background: #0e1117; color: #e8eef6; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 24px 32px; }}
  h1 {{ font-size: 24px; margin: 0 0 8px 0; color: #ffffff; }}
  .sub {{ color: #9db0c8; margin-bottom: 24px; font-size: 14px; line-height: 1.5; }}
  section {{ margin-bottom: 36px; padding: 18px 20px; background: #151b24; border-radius: 12px; border: 1px solid #253042; }}
  h2 {{ font-size: 18px; margin: 0 0 14px 0; color: #dceaff; border-bottom: 1px solid #253042; padding-bottom: 8px; }}
  .card {{ margin-bottom: 18px; background: #0f141c; padding: 12px; border-radius: 8px; border: 1px solid #1f2938; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; margin-right: 8px; }}
  .v21 {{ background: #14532d; color: #86efac; }}
  .v20 {{ background: #423310; color: #fde047; }}
  .v1 {{ background: #5c1f24; color: #fca5a5; }}
  .fname {{ font-family: ui-monospace, Menlo, monospace; font-size: 12px; color: #93a7c2; margin-bottom: 8px; }}
  img {{ width: 100%; height: auto; border-radius: 4px; display: block; }}
  video {{ width: 100%; max-width: 1440px; border-radius: 4px; display: block; background: #000; }}
</style>
</head>
<body>
<h1>{title_tag}（{subtitle}）画质门控看板</h1>
<div class="sub">
  直接对照此前目检样本的 1024x1024 高频酷刑图（含 1:1 320px 放大）与 480x832 明亮运动视频，重点核查：<strong>1. FLUX->Wan2.1/Wan2.2 毛发与日文招牌锐度；2. FLUX->SDXL 零水平扫描线与自然色彩；3. DC-AE32->FLUX 零网格斑；4. 480p 视频眼部/人脸清晰、零重影、零编织纹</strong>。
</div>
"""
    ]

    # Section 1: 1024^2 High-Freq Torture Test + 1:1 Pixel Zoom
    d2 = v2_dir / "gate_2d_1024"
    if d2.exists():
        parts.append("<section><h2>1. 1024x1024 高频酷刑测试（含 1:1 局部像素放大，核查零扫描线、零网格斑与毛发/文字锐度）</h2>\n")
        for jp in sorted(d2.glob("*.jpg")):
            rel = f"gate_2d_1024/{jp.name}"
            parts.append(
                f'<div class="card"><div class="fname"><span class="tag v21">{title_tag}</span>{rel}</div>'
                f'<a href="{rel}" target="_blank"><img src="{rel}" /></a></div>\n'
            )
            if prev_v2_dir is not None and (prev_v2_dir / "gate_2d_1024" / jp.name).exists() and "zoom1to1" in jp.name:
                rel_p = f"../{prev_v2_dir.name}/gate_2d_1024/{jp.name}"
                parts.append(
                    f'<div class="card"><div class="fname"><span class="tag v20">{prev_label}</span>{jp.name}</div>'
                    f'<a href="{rel_p}" target="_blank"><img src="{rel_p}" /></a></div>\n'
                )
        if (v1_dir / "gallery_transcode").exists():
            for old_name in [
                "img1024_flux_wan22_dcae_p08_bengal_tiger.jpg",
                "img1024_flux_wan22_dcae_p13_shinjuku_signs.jpg",
                "img1024_flux_wan22_dcae_p14_bakery_menu.jpg",
            ]:
                old_p = v1_dir / "gallery_transcode" / old_name
                if old_p.exists():
                    rel_old = f"../user_inspection/gallery_transcode/{old_name}"
                    parts.append(
                        f'<div class="card"><div class="fname"><span class="tag v1">旧版 V1 对照（模糊+网格斑）</span>{old_name}</div>'
                        f'<a href="{rel_old}" target="_blank"><img src="{rel_old}" /></a></div>\n'
                    )
        parts.append("</section>\n")

    # Section 2: 480x832x33f Bright Motion Videos + Side-by-Side MP4s
    d3 = v2_dir / "gate_3d_480p"
    if d3.exists():
        parts.append("<section><h2>2. 480x832 明亮运动视频与并排 MP4（核查零重影、眼部/物体锐度、真实 Wan2.1/Hunyuan 解码清晰度）</h2>\n")
        for vp in sorted(d3.glob("*.mp4")):
            rel = f"gate_3d_480p/{vp.name}"
            parts.append(
                f'<div class="card"><div class="fname"><span class="tag v21">{title_tag} MP4</span>{rel}</div>'
                f'<video controls loop muted playsinline preload="metadata"><source src="{rel}" type="video/mp4" /></video></div>\n'
            )
        for jp in sorted(d3.glob("*.jpg")):
            rel = f"gate_3d_480p/{jp.name}"
            parts.append(
                f'<div class="card"><div class="fname"><span class="tag v21">{title_tag}</span>{rel}</div>'
                f'<a href="{rel}" target="_blank"><img src="{rel}" /></a></div>\n'
            )
            if prev_v2_dir is not None and (prev_v2_dir / "gate_3d_480p" / jp.name).exists() and "motion5f" in jp.name:
                rel_p = f"../{prev_v2_dir.name}/gate_3d_480p/{jp.name}"
                parts.append(
                    f'<div class="card"><div class="fname"><span class="tag v20">{prev_label}</span>{jp.name}</div>'
                    f'<a href="{rel_p}" target="_blank"><img src="{rel_p}" /></a></div>\n'
                )
        parts.append("</section>\n")

    parts.append("</body></html>\n")
    out_html = v2_dir / "index.html"
    out_html.write_text("".join(parts), encoding="utf-8")
    print(f"[V2-Gate HTML] Built {out_html}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", required=True)
    ap.add_argument("--v1-dir", default="")
    ap.add_argument("--prev-v2-dir", default="")
    ap.add_argument("--title", default="UniLatent-V3")
    ap.add_argument("--subtitle", default="固定原生 8x Wan 2.1 16ch 锚点 + Flat Isotropic Pre-Norm 主干 + 2D Haar DWT")
    ap.add_argument("--prev-label", default="上一版 V2.1 对照")
    args = ap.parse_args()
    v2p = Path(args.v2_dir)
    v1p = Path(args.v1_dir) if args.v1_dir else v2p.parent / "user_inspection"
    prevp = Path(args.prev_v2_dir) if args.prev_v2_dir else None
    build_v2_gate_html(v2p, v1p, title_tag=args.title, prev_v2_dir=prevp, subtitle=args.subtitle, prev_label=args.prev_label)
