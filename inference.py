"""
inference.py — UTAE sliding-window inference for Sentinel-1 GeoTIFF tiles.

Pipeline:
    input GeoTIFFs (same format as training)
        -> sliding window with overlap -> distance-weighted blending
        -> probability map [0, 1] per tile
        -> binary alert at threshold
        -> (optional) VRT mosaic of all tiles

Usage:
    python inference.py --input data/UTAE_Bagua/ --output results/Bagua/

    # Different extraction period
    python inference.py \\
        --input      data/Bagua_2025/ \\
        --output     results/Bagua_2025/ \\
        --start-date 2023-06-01 \\
        --end-date   2025-09-30

    # Lower threshold for higher recall
    python inference.py --input data/UTAE_Bagua/ --output results/ --threshold 0.35

Arguments:
    --model      PT   checkpoint path                    (default: checkpoints/mejor_modelo.pt)
    --input      DIR  input directory with GeoTIFFs
    --output     DIR  output directory
    --variant    STR  ligero|base|grande                 (default: base)
    --start-date STR  S1 period start                   (default: 2022-06-01)
    --end-date   STR  S1 period end                     (default: 2024-09-30)
    --threshold  F    probability threshold [0, 1]      (default: 0.50)
    --batch      N    patches per inference batch        (default: 16)
    --stride     N    stride in px (64=50% overlap)     (default: 64)
    --patch      N    patch size                        (default: 128)
    --workers    N    DataLoader workers                (default: 4)
    --no-mosaic       skip VRT mosaic creation

Outputs per tile (in --output/):
    {tile}_resultado.tif  -- 3 bands: probability, binary alert, forest mask
Summary:
    resumen_alertas.csv   -- per-tile statistics
    mosaico_alertas.vrt   -- virtual mosaic for QGIS (when GDAL is available)
"""

import sys
import csv
import time
import argparse
import subprocess
from pathlib import Path

import numpy as np
import rasterio
import rasterio.transform
import torch
from torch.amp import autocast

from model import crear_utae
from dataset import normalizar_s1, generar_ventanas, calcular_doys


# --- Helpers ---

def _peso_parche(patch_size: int) -> np.ndarray:
    """
    Distance-to-border weight map for overlap blending.
    Border pixels get lower weight (less spatial context); centre gets weight 1.0.
    Eliminates visible seams where adjacent patches meet.
    """
    y, x = np.mgrid[0:patch_size, 0:patch_size]
    dist = np.minimum(
        np.minimum(y, patch_size - 1 - y),
        np.minimum(x, patch_size - 1 - x)
    ).astype(np.float64) + 1.0    # +1 so border pixels have weight > 0
    return dist / dist.max()       # [patch_size, patch_size] float64


def _posiciones_sliding(H: int, W: int, patch_size: int, stride: int) -> list:
    """
    Generate all (top, left) positions with guaranteed full-tile coverage.

    Standard stride steps can leave a trailing strip uncovered at the right/bottom edge.
    If the last step doesn't reach the edge, append max(0, dim - patch_size) to close the gap.
    The resulting extra overlap is handled correctly by the weighted blending.
    """
    def coordenadas(dim):
        coords = list(range(0, dim - patch_size + 1, stride))
        if not coords or coords[-1] + patch_size < dim:
            coords.append(max(0, dim - patch_size))
        return coords
    return [(r, c) for r in coordenadas(H) for c in coordenadas(W)]


# --- Tile inference ---

def inferir_tile(
    modelo,
    ruta_entrada: Path,
    doys_tensor:  torch.Tensor,
    device,
    batch_size:  int = 16,
    stride:      int = 64,
    patch_size:  int = 128,
) -> tuple:
    """
    Sliding-window inference over a full tile. Patches are blended using distance-to-border
    weights to eliminate boundary artifacts.

    Returns (prob_map [H, W] float32, forest_mask [H, W] float32, rasterio_profile).
    Pixels outside the 2022 primary forest mask are set to NaN.
    """
    with rasterio.open(ruta_entrada) as src:
        data   = src.read().astype(np.float32)  # [N_bands, H, W]
        perfil = src.profile.copy()
        H, W   = src.height, src.width

    n_bandas    = data.shape[0]
    n_bandas_s1 = n_bandas - 3
    n_ventanas  = n_bandas_s1 // 3

    T_modelo = doys_tensor.shape[0]
    if n_ventanas != T_modelo:
        raise ValueError(
            f"{ruta_entrada.name}: tile has {n_ventanas} temporal windows, "
            f"expected {T_modelo}. Check --fecha-inicio / --fecha-fin."
        )

    s1      = torch.from_numpy(data[:n_bandas_s1]).reshape(n_ventanas, 3, H, W)
    s1      = normalizar_s1(s1)
    mascara = data[n_bandas_s1 + 2]    # [H, W] primary forest mask

    posiciones   = _posiciones_sliding(H, W, patch_size, stride)
    pesos_centro = _peso_parche(patch_size)

    # float64 accumulators: summing many float32 values loses precision
    acum_prob  = np.zeros((H, W), dtype=np.float64)
    acum_pesos = np.zeros((H, W), dtype=np.float64)

    doys_np = doys_tensor.round().long()

    modelo.eval()
    with torch.no_grad():
        for i in range(0, len(posiciones), batch_size):
            lote_pos = posiciones[i : i + batch_size]
            B        = len(lote_pos)

            x_lote = torch.stack([
                s1[:, :, top : top + patch_size, left : left + patch_size]
                for top, left in lote_pos
            ]).to(device)                                                    # [B, T, C, p, p]

            doys_lote = doys_np.unsqueeze(0).expand(B, -1).to(device)       # [B, T]

            with autocast(device.type):
                logits = modelo(x_lote, doys_lote).squeeze(1)               # [B, p, p]

            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)

            for j, (top, left) in enumerate(lote_pos):
                acum_prob [top : top + patch_size, left : left + patch_size] += probs[j] * pesos_centro
                acum_pesos[top : top + patch_size, left : left + patch_size] += pesos_centro

    mapa_prob = (acum_prob / (acum_pesos + 1e-10)).astype(np.float32)
    mapa_prob[mascara < 0.5] = np.nan   # mask non-forest pixels

    return mapa_prob, mascara, perfil


# --- Output ---

def guardar_resultado(
    ruta_salida:  Path,
    mapa_prob:    np.ndarray,
    mascara:      np.ndarray,
    perfil:       dict,
    umbral:       float,
    fecha_inicio: str,
    fecha_fin:    str,
):
    """
    Write a 3-band GeoTIFF:
        Band 1 -- probability  float32 [0, 1], NaN outside primary forest
        Band 2 -- binary alert float32  1 if prob >= umbral AND inside forest
        Band 3 -- forest mask  float32  same as input mask (for reference)

    deflate + predictor=2: lossless compression, works well on float rasters.
    """
    alerta = np.where(
        np.isnan(mapa_prob),
        np.uint8(0),
        (mapa_prob >= umbral).astype(np.uint8)
    )

    perfil.update(
        count=3, dtype='float32', nodata=np.nan,
        compress='deflate', predictor=2,
    )

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ruta_salida, 'w', **perfil) as dst:
        dst.write(mapa_prob, 1)
        dst.write(alerta.astype(np.float32), 2)
        dst.write(mascara.astype(np.float32), 3)
        dst.update_tags(
            PERIOD      = f"{fecha_inicio} / {fecha_fin}",
            THRESHOLD   = str(umbral),
            DESCRIPTION = "UTAE deforestation probability map",
        )
        dst.set_band_description(1, 'Deforestation probability [0-1]')
        dst.set_band_description(2, f'Binary alert (threshold={umbral})')
        dst.set_band_description(3, 'Primary forest mask 2022')


def crear_mosaico_vrt(tiles_salida: list, ruta_vrt: Path):
    """
    Build a GDAL VRT referencing all output tiles — opens as one virtual raster in QGIS.
    VRT is an XML pointer file (~10 KB); no pixel data is copied.
    Requires gdalbuildvrt in PATH: conda install -c conda-forge gdal
    """
    try:
        subprocess.run(
            ['gdalbuildvrt', '-separate', '-resolution', 'highest',
             str(ruta_vrt)] + [str(t) for t in tiles_salida],
            capture_output=True, text=True, check=True,
        )
        print(f"  VRT mosaic: {ruta_vrt}")
    except FileNotFoundError:
        print("  [warning] gdalbuildvrt not found -- skipping VRT mosaic")
    except subprocess.CalledProcessError as e:
        print(f"  [warning] VRT creation failed: {e.stderr.strip()}")


# --- Main ---

def procesar_directorio(args):
    """Load model, run inference on all input tiles, write results and summary CSV."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    modelo    = crear_utae(args.variant).to(device)
    ruta_ckpt = Path(args.model)
    if not ruta_ckpt.exists():
        print(f"ERROR: checkpoint not found at {ruta_ckpt}")
        sys.exit(1)

    ckpt = torch.load(ruta_ckpt, map_location=device)
    modelo.load_state_dict(ckpt['modelo'])
    modelo.eval()

    epoca_entrenada = ckpt.get('epoca', '?')
    mejor_f1        = ckpt.get('mejor_f1', float('nan'))
    print(f"UTAE-{args.variant}  epoch={epoca_entrenada}  best_val_F1={mejor_f1:.4f}")

    ventanas = generar_ventanas(args.start_date, args.end_date)
    doys     = calcular_doys(ventanas).round().long()   # float32 -> long for nn.Embedding
    print(f"Period: {args.start_date} -> {args.end_date}  ({len(ventanas)} windows, T={len(doys)})")

    dir_entrada = Path(args.input)
    tiles       = sorted(dir_entrada.glob('*.tif'))
    if not tiles:
        print(f"ERROR: no .tif files in {dir_entrada}")
        sys.exit(1)
    print(f"Tiles to process: {len(tiles)}\n")

    dir_salida   = Path(args.output)
    dir_salida.mkdir(parents=True, exist_ok=True)
    tiles_salida = []
    resumen      = []

    t0_total = time.time()
    for i, ruta in enumerate(tiles, 1):
        print(f"[{i:3d}/{len(tiles)}] {ruta.name} ...", end='  ', flush=True)
        t0 = time.time()

        try:
            mapa_prob, mascara, perfil = inferir_tile(
                modelo=modelo, ruta_entrada=ruta, doys_tensor=doys, device=device,
                batch_size=args.batch, stride=args.stride, patch_size=args.patch,
            )

            ruta_salida = dir_salida / (ruta.stem + '_resultado.tif')
            guardar_resultado(
                ruta_salida=ruta_salida, mapa_prob=mapa_prob, mascara=mascara,
                perfil=perfil, umbral=args.threshold,
                fecha_inicio=args.start_date, fecha_fin=args.end_date,
            )
            tiles_salida.append(ruta_salida)

            validos  = ~np.isnan(mapa_prob)
            n_bosque = int(validos.sum())
            n_alerta = int((mapa_prob[validos] >= args.threshold).sum())
            pct      = n_alerta / n_bosque * 100 if n_bosque > 0 else 0.0
            prob_med = float(np.nanmean(mapa_prob))

            resumen.append({
                'tile': ruta.name, 'pixels_bosque': n_bosque,
                'pixels_alerta': n_alerta, 'pct_alerta': f"{pct:.2f}",
                'prob_media': f"{prob_med:.4f}", 'tiempo_s': f"{time.time()-t0:.1f}",
            })
            print(f"{time.time()-t0:.1f}s  |  forest={n_bosque:,}px  alert={n_alerta:,}px ({pct:.1f}%)")

        except Exception as e:
            print(f"ERROR -- {e}")
            resumen.append({'tile': ruta.name, 'pixels_bosque': 0,
                            'pixels_alerta': 0, 'pct_alerta': 'ERROR',
                            'prob_media': 'ERROR', 'tiempo_s': '0'})

    ruta_csv = dir_salida / 'resumen_alertas.csv'
    if resumen:
        with open(ruta_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(resumen[0].keys()))
            w.writeheader()
            w.writerows(resumen)

        total_bosque = sum(int(r['pixels_bosque']) for r in resumen if r['pixels_bosque'] != 0)
        total_alerta = sum(int(r['pixels_alerta']) for r in resumen if r['pixels_alerta'] != 0)
        pct_total    = total_alerta / total_bosque * 100 if total_bosque > 0 else 0

        print(f"\n{'-'*55}")
        print(f"SUMMARY")
        print(f"  Tiles processed : {len(tiles_salida)}/{len(tiles)}")
        print(f"  Forest pixels   : {total_bosque:,}")
        print(f"  Alert pixels    : {total_alerta:,}  ({pct_total:.2f}%)")
        print(f"  Threshold       : {args.threshold}")
        print(f"  Alert area      : ~{total_alerta * 0.04:.0f} ha  (at 20 m/px)")
        print(f"  Total time      : {(time.time()-t0_total)/60:.1f} min")
        print(f"  Summary CSV     : {ruta_csv}")

    if not args.no_mosaic and tiles_salida:
        crear_mosaico_vrt(tiles_salida, dir_salida / 'mosaico_alertas.vrt')

    print(f"\nOutput: {dir_salida.resolve()}/\n")


def parsear_args():
    p = argparse.ArgumentParser(description='UTAE inference -- deforestation probability maps')
    p.add_argument('--model',        default='checkpoints/mejor_modelo.pt',
                   help='Path to checkpoint .pt')
    p.add_argument('--input',        required=True,
                   help='Directory with input GeoTIFFs (UTAE format)')
    p.add_argument('--output',       required=True,
                   help='Output directory for probability maps')
    p.add_argument('--variant',      default='base',
                   choices=['ligero', 'base', 'grande'])
    p.add_argument('--start-date',   default='2022-06-01', dest='start_date',
                   help='Start of S1 period used in extraction')
    p.add_argument('--end-date',     default='2024-09-30', dest='end_date',
                   help='End of S1 period used in extraction')
    p.add_argument('--threshold',    default=0.50, type=float,
                   help='Probability threshold for binary alert (default 0.5)')
    p.add_argument('--batch',        default=16,   type=int,
                   help='Patches per inference batch')
    p.add_argument('--stride',       default=64,   type=int,
                   help='Sliding window stride in px (64 = 50%% overlap with patch=128)')
    p.add_argument('--patch',        default=128,  type=int,
                   help='Patch size (must match training)')
    p.add_argument('--workers',      default=4,    type=int)
    p.add_argument('--no-mosaic',    action='store_true', dest='no_mosaic',
                   help='Skip VRT mosaic creation')
    return p.parse_args()


if __name__ == '__main__':
    args = parsear_args()
    procesar_directorio(args)
