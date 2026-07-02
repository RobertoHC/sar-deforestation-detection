"""
validation.py
Visual sanity check for UTAE-format GeoTIFF tiles exported by extraction.py.

Shows a 2×3 dashboard per tile:
    Row 1 — S1 VV first timestep (Jun 2022) | S1 VV last timestep (Sep 2024) | RADD label
    Row 2 — S1 VH last timestep             | VV/VH ratio last timestep       | Forest mask

The temporal comparison (first vs. last VV) makes deforested areas visually obvious:
forest typically has VV ≈ -7 dB; cleared land drops toward -15 to -20 dB.

Usage:
    python validation.py              # reads first .tif found under data/
"""

import os
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from glob import glob


def validar_tile(ruta_tiff: str):
    print(f"Rendering: {os.path.basename(ruta_tiff)}")

    with rasterio.open(ruta_tiff) as src:
        print(f"  Dimensiones : {src.width}×{src.height} px")
        print(f"  Bandas      : {src.count}")
        print(f"  CRS         : {src.crs}")
        tensor = src.read().astype(np.float32)

    n_bandas    = tensor.shape[0]
    n_bandas_s1 = n_bandas - 3          # VV + VH + ratio × T
    n_ventanas  = n_bandas_s1 // 3      # número de timesteps T

    # Reemplazar NoData por NaN
    tensor[tensor < -9000] = np.nan

    # Índices de bandas
    idx_vv_ini    = 0
    idx_vv_fin    = (n_ventanas - 1) * 3
    idx_vh_fin    = (n_ventanas - 1) * 3 + 1
    idx_ratio_fin = (n_ventanas - 1) * 3 + 2
    idx_radd      = n_bandas_s1
    idx_mascara   = n_bandas_s1 + 2

    vv_ini    = tensor[idx_vv_ini]
    vv_fin    = tensor[idx_vv_fin]
    vh_fin    = tensor[idx_vh_fin]
    ratio_fin = tensor[idx_ratio_fin]
    radd      = tensor[idx_radd]
    mascara   = tensor[idx_mascara]

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(
        f'{os.path.basename(ruta_tiff)}\n'
        f'T={n_ventanas} timesteps bi-semanales  ·  {n_bandas} bandas totales',
        fontsize=14, fontweight='bold',
    )

    VV_MIN, VV_MAX = -25, 0

    im00 = axes[0, 0].imshow(vv_ini, cmap='gray', vmin=VV_MIN, vmax=VV_MAX)
    axes[0, 0].set_title('S1 VV — Timestep 0  (jun 2022)', fontsize=12)
    axes[0, 0].axis('off')
    fig.colorbar(im00, ax=axes[0, 0], fraction=0.046, pad=0.04, label='dB')

    im01 = axes[0, 1].imshow(vv_fin, cmap='gray', vmin=VV_MIN, vmax=VV_MAX)
    axes[0, 1].set_title(f'S1 VV — Timestep {n_ventanas-1}  (sep 2024)', fontsize=12)
    axes[0, 1].axis('off')
    fig.colorbar(im01, ax=axes[0, 1], fraction=0.046, pad=0.04, label='dB')

    im02 = axes[0, 2].imshow(radd, cmap='Reds', vmin=0, vmax=1)
    axes[0, 2].set_title('RADD label  (2022-2024 alerts)', fontsize=12)
    axes[0, 2].axis('off')
    fig.colorbar(im02, ax=axes[0, 2], fraction=0.046, pad=0.04)

    im10 = axes[1, 0].imshow(vh_fin, cmap='gray', vmin=-32, vmax=-10)
    axes[1, 0].set_title(f'S1 VH — Timestep {n_ventanas-1}  (sep 2024)', fontsize=12)
    axes[1, 0].axis('off')
    fig.colorbar(im10, ax=axes[1, 0], fraction=0.046, pad=0.04, label='dB')

    im11 = axes[1, 1].imshow(ratio_fin, cmap='RdYlGn', vmin=0, vmax=15)
    axes[1, 1].set_title(f'Ratio VV/VH — Timestep {n_ventanas-1}', fontsize=12)
    axes[1, 1].axis('off')
    fig.colorbar(im11, ax=axes[1, 1], fraction=0.046, pad=0.04, label='dB')

    im12 = axes[1, 2].imshow(mascara, cmap='Greens', vmin=0, vmax=1)
    axes[1, 2].set_title('Primary forest mask  (2022)', fontsize=12)
    axes[1, 2].axis('off')
    fig.colorbar(im12, ax=axes[1, 2], fraction=0.046, pad=0.04)

    plt.tight_layout()

    nombre_salida = ruta_tiff.replace('.tif', '_UTAE_audit.png')
    plt.savefig(nombre_salida, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {os.path.basename(nombre_salida)}")
    plt.close(fig)


if __name__ == '__main__':
    directorio = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    tiles = sorted(glob(os.path.join(directorio, '**', '*.tif'), recursive=True))

    if not tiles:
        print(f"No .tif files found in {directorio}")
        print("Run extraction.py first and place tiles in data/UTAE_<Region>/")
    else:
        print(f"{len(tiles)} tile(s) found. Rendering first...")
        validar_tile(tiles[0])
