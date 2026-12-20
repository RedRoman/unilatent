# UniLatent Paper-Wide Visual Case Manifest (`figure_case_manifest.md`)

**Source Provenance**: All visual outputs generated directly from the frozen UniLatent foundation backbone (zero cross-VAE pairs) across curated $1024^2$ 2D benchmarks, $480\text{p}$ dynamic 3D video benchmarks, external bright-daylight InsAVE-4, and genuine $28$-step MiniMax-H3 DiT `[Gen]` latents.
**Main-Body Zero-Reuse Policy**: All **7 main-body visual result figures** (**4 single-column** + **3 double-column**: `Fig 1`, `Fig 3`, `Fig 4`, `Fig 5`, `Fig 7`, `Fig 9`, `Fig 10`) span **33 mutually exclusive scenes** (`90+` visual tiles right inside the 8-page main body!) with **ZERO cross-figure case reuse (`CROSS_FIGURE_CASE_REUSE = 0`)**. Extended Appendix D galleries (`Figs 11--13`) provide 122 additional multi-route, 5-frame temporal, and full 6-application tiles.

## Main-Body Visual Figures (7 Figures = 4 Single-Col + 3 Double-Col, 33 Mutually Exclusive Scenes)

| Figure | Span / Page | Capability Demonstrated | Exclusive Scene Case(s) | Semantic Domain |
|---|---|---|---|---|
| **Fig 1 (Teaser)** | Double-Col, P1 | $32\times\!\to\!8\times$ 2D, 2D$\to$3D, Unseen 3D, $32\times$ 3D | Bengal Tiger (+ 1:1 loupe), Meadow Woman, Florence Skyline, Alpine Train (**4**) | Wildlife, Editorial Portrait, Historic Architecture, Mountain Rail |
| **Fig 3 (SC #1)** | **Single-Col, P3** | Multi-Frame 480p Temporal Consistency ($t=0,16,32$ vs Oracle) | Playful Puppy (`H3→HY*`), Track Athletes (`H3→W2.2*`), Harbor Boats (`W2.1→LTX`), Ocean Waves (`Cog→W2.1`) (**4**, 16 tiles) | Pet Motion, Athletics, Coastal Harbor, Ocean Waves |
| **Fig 4 (SC #2)** | **Single-Col, P4 Col 1** | Multi-Domain $1024^2$ 2D Zero-Pair Routes | Ocean Surfer (`p05`), Orange Tulips (`p09`), Embroidered Portrait (`p02`) (**3**, 12 tiles) | Ocean Spray, Macro Botanicals, Textile Portrait |
| **Fig 5 (SC #3)** | **Single-Col, P4 Col 2** | Native $\mathcal{U}$-Compositing (App 6) & $8\times$ 2D Compression (App 5A) | 3D+3D Beach+Moto (`v14+v06`), 2D+3D Parrots+Highway (`p07+v07`), Desert Caravan (`p06`), Blue Glacier (`p10`) (**4**, 12 tiles) | Cross-Model 3D Fusion, Cross-Modal 2D+3D Fusion, Desert Sunset, Glacier |
| **Fig 7 (DC #2)** | Double-Col, P6 | 2D 1:1 Text/Neon, InsAVE-4 Daylight, Unseen & $32\times$ 3D | Bakery Menu (`p14`), Shinjuku Neon (`p13`), InsAVE Forest (`00052`), Pool (`00208`), Train (`00256`), House (`00024`), Girl+Eggs (`v01`), Reef Shark (`v10`) (**8**, 19 tiles) | Typography, Night Neon, Forest, Pool, Train, Daylight House, Portrait, Underwater |
| **Fig 9 (DC #3)** | Double-Col, P8 | Frozen 1K SR `[Gen]` (App 2), 5B I2V/V2V (App 3), SDXL SDEdit/Inpaint (App 4A/4B) | Wicker Basket (`gen_c0`), Breeze Car (`app3a`), Daylight Car (`app3b`), Sneaker Lacing (`gen_c1`), Cappadocia Ghibli (`p15`), Winter Bridge Oil (`p03`), Fjord Yacht Inpaint (`p04`) (**7**, 14 tiles) | Diffusion `[Gen]` Crafts/Footwear, Vehicles, Aerial Anime, Winter Oil, Fjord Yacht |
| **Fig 10 (SC #4)** | **Single-Col, P8 Col 1** | App 1 `23 MB` FlashDecoder & App 2 UltraFlash 1K Video SR `[Enc]` | Fashion Floral (`v02`), Artisan Crafts (`v12`), City Cranes (`v04`) (**3**, 12 tiles) | Editorial Magenta Portrait, Tabletop Crafts, Urban Cranes |

## Extended Appendix D Visual Galleries (Pages 13--15: Figs 11--13, 122 Tiles)

| Figure | Page | Scope | Asset Directory |
|---|---|---|---|
| **Fig 11 (App 2D)** | P13 | 6 $1024^2$ domains × 5 routes + 1:1 detail crops (42 tiles) | `gallery_v85_staging/gallery_2d/` |
| **Fig 12 (App 3D)** | P14 | 6 dynamic 480p 5-frame temporal filmstrips ($t=0,8,16,24,32$) + 3 InsAVE-4 clips (42 tiles) | `gallery_v85_staging/temporal_3d/`, `insave4_multi/` |
| **Fig 13 (App Eco)** | P15 | Full 6-application panoramic gallery including 2 additional native $\mathcal{U}$-compositing pairs (38 tiles) | `gallery_v85_staging/app{1,2,4,5a,5b,6}_*/`, `teaser_assets/app3*.png` |
