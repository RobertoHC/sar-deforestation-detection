# Deforestation Early Detection — Peruvian Amazon

Pixel-level deforestation alerts from **Sentinel-1 SAR bi-weekly time series** using
[UTAE](https://arxiv.org/abs/2107.07458) (U-Net with Temporal Attention Encoder).
Covers 6 provinces across the Peruvian Amazon with geographically disjoint
train / validation / test splits.

## Why SAR?

Optical imagery (Sentinel-2, Landsat) is unusable here — the Peruvian Amazon has
70–80% cloud cover year-round. Sentinel-1 SAR penetrates clouds and captures surface
changes within days, making near-real-time alerts feasible.

## Pipeline

| Step | Script | Description |
|------|--------|-------------|
| 0 | `filter_shapefile.py` | Extract 2024 loss polygons from Geobosques (7.3 M → ~50 K features) |
| 1 | `extraction.py` | Export bi-weekly S1 composites + RADD/Hansen labels via Google Earth Engine |
| 2 | `validation.py` | Visual sanity-check of exported GeoTIFF tensors |
| 3 | `dataset.py` | PyTorch Dataset with geographic train/val/test split |
| 4 | `model.py` | UTAE architecture (shared encoder + LTAE bottleneck) |
| 5 | `train.py` | Training loop (Focal Loss, AdamW, cosine LR, mixed precision) |
| 6 | `inference.py` | Sliding-window inference with distance-weighted blending → probability maps |

## Quickstart

### Installation

```bash
git clone https://github.com/RobertoHC/sar-deforestation-detection.git
cd DeforestationProject
pip install -r requirements.txt
```

### Data

See [`data/README.md`](data/README.md) for download and GEE export instructions.

### Training

```bash
python train.py  # UTAE-base, geographic split, 60 epochs
python train.py --variant ligero  # lighter model (~2.3 M params, faster)
python train.py --resume  # resume from checkpoints/ultimo_modelo.pt
python train.py --batch 2  # for GPUs with ≤8 GB VRAM
```

### Inference

```bash
python inference.py \
    --input data/UTAE_Bagua/ \
    --output results/Bagua/
```

Outputs per tile: probability map (float32), binary alert (threshold = 0.5), forest mask.
A VRT mosaic for QGIS is created automatically when GDAL is available.

## Project Structure

```
.
├── filter_shapefile.py    # Step 0 — filter Geobosques shapefile by year
├── extraction.py          # Step 1 — GEE export: 6 regions, bi-weekly S1, RADD + Hansen labels
├── validation.py          # Step 2 — visual audit of exported tiles (S1 temporal comparison)
├── dataset.py             # Step 3 — UTAEDeforestacionDataset + weighted DataLoaders
├── model.py               # Step 4 — UTAE: shared encoder, LTAE bottleneck, temporal skip aggregation
├── train.py               # Step 5 — Focal Loss, AdamW, cosine LR, early stopping, CSV logging
├── inference.py           # Step 6 — sliding-window inference → GeoTIFF probability maps
├── data/
│   └── README.md          # how to obtain and prepare the datasets
├── checkpoints/           # saved model weights (git-ignored)
├── results/               # inference outputs (git-ignored)
└── requirements.txt
```

## Data

| Source | Role | Notes |
|--------|------|-------|
| Sentinel-1 GRD (ESA / GEE) | Input features | Bi-weekly VV, VH, VV/VH composites at 20 m |
| RADD Alerts (Wageningen Univ.) | Primary labels | Confirmed alerts ≥ 2 (2022–2024) |
| Hansen GFC 2025 v1.13 (UMD) | Secondary labels | Annual forest loss 2022–2024, cross-validation only |
| Geobosques (SERNANP / MINAM Peru) | Auxiliary labels | Polygon-level loss 2024 |

### Study Regions

| Region | Province | Department | Driver | Split |
|--------|----------|------------|--------|-------|
| Padre Abad | Padre Abad | Ucayali | Roads, coca, cacao | Train |
| Coronel Portillo | Coronel Portillo | Ucayali | Palm oil, cattle ranching | Train |
| Leoncio Prado | Leoncio Prado | Huánuco | Coca, coffee, cattle | Train |
| Tambopata (La Pampa) | Tambopata | Madre de Dios | Illegal gold mining | Train |
| Alto Amazonas (Yurimaguas) | Alto Amazonas | Loreto | Floodplain palm, subsistence farming | Val |
| Bagua | Bagua | Amazonas | Coffee, cacao, smallholders | **Test** |

The test region (Bagua) is the hardest generalization case: smallholder parcels of 1–5 ha
in montane–Amazonian transition forest, never seen during training or hyperparameter tuning.

## Model

UTAE processes T = 54 bi-weekly Sentinel-1 composites (Jun 2022 – Sep 2024) simultaneously:

- **Shared encoder** — same CNN weights for all T timesteps (stacked as a batch)
- **LTAE bottleneck** — single learned query per head; attention weights shared across spatial
  positions → O(T·C) instead of O(T·H·W·C)
- **Temporal skip aggregation** — bottleneck attention weights re-aggregate encoder skips at
  every decoder level, so the "when" propagates across all spatial scales
- **Output** — per-pixel logit → sigmoid → probability map [0, 1]

```
Variant   Params    VRAM (fp16, B=4)
ligero     2.3 M      ~1.2 GB
base       9.2 M      ~3.0 GB   ← recommended
grande    36.0 M     ~10.0 GB
```

**Training:** Focal Loss (α = 0.75, γ = 2.0), AdamW (lr = 3e-4, wd = 1e-4), cosine
annealing, fp16 mixed precision, WeightedRandomSampler (~12% positive pixels), early
stopping on val F1 (patience = 12 epochs)

## Results

Evaluation is geographic: **Bagua (Amazonas)** is the test region, never seen during
training or hyperparameter tuning. Metrics (F1, recall, precision, IoU) are computed on
primary forest pixels only, accumulating pixel-level TP/FP/FN across the full set rather
than averaging per-batch to handle the ~12% positive-pixel imbalance correctly.

*Full training requires ~315 GeoTIFF tiles from GEE (~35–40 GB). Metrics will be added
once the export and training run are complete.*

## References

- [UTAE](https://arxiv.org/abs/2107.07458) — Garnot & Landrieu, ICCV 2021
- [RADD Alerts](https://www.nature.com/articles/s41893-021-00747-1) — Reiche et al., Nature Sustainability 2021
- [Hansen GFC](https://science.sciencemag.org/content/342/6160/850) — Hansen et al., Science 2013

## Known issues / TODO

- GEE export for Coronel Portillo keeps timing out around tile 40; need to split the grid
- `WeightedRandomSampler` recomputes patch weights every run — slow for large datasets, should cache to disk
- inference.py mosaic VRT doesn't preserve nodata correctly when tiles have different CRS zones (Bagua vs Tambopata)
- need to test on at least one 2025 S1 image to confirm the pipeline generalises past the training period
