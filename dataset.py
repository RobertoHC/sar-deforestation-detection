"""
dataset.py
PyTorch dataset for multi-region UTAE training — Peruvian Amazon deforestation.

GeoTIFF band layout (exported by extraction.py):
    bands 0..T*3-1  :  S1 time series — [VV_t, VH_t, ratio_t] per 15-day window
    band  T*3       :  Label_RADD     (primary ground truth, 0/1)
    band  T*3+1     :  Label_Hansen   (cross-validation only, not used in training)
    band  T*3+2     :  Mascara_Bosque (primary forest cover 2022, 0/1)

Dataset returns per patch:
    x       [T, 3, H, W]  normalised S1
    fechas  [T]           day-of-year per window centre
    y       [H, W]        RADD label (binary)
    mascara [H, W]        forest mask
    region  str           source region name
"""

import os
import glob
import random
import datetime
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import rasterio

# --- Config (must match extraction.py) ---

FECHA_INICIO  = '2022-06-01'
FECHA_FIN     = '2024-09-30'
DIAS_VENTANA  = 15

PATCH_SIZE = 128   # 128 px x 20 m = 2.56 km; fits ~3 GB VRAM (fp16, B=4, T=54)
TILE_SIZE  = 500   # GEE export size (10 km / 20 m)

# Fixed physical S1 bounds in dB — keeps values comparable across regions without per-dataset stats
S1_VMIN = torch.tensor([-25.0, -32.0,  0.0])   # [VV, VH, ratio]
S1_VMAX = torch.tensor([  5.0,  -5.0, 15.0])

NOMBRES_REGIONES = [
    'UTAE_PadreAbad',
    'UTAE_CoronelPortillo',
    'UTAE_LeoncioPrado',
    'UTAE_Tambopata',
    'UTAE_AltoAmazonas',
    'UTAE_Bagua',
]

SPLIT_GEOGRAFICO = {
    'train': ['UTAE_PadreAbad', 'UTAE_CoronelPortillo', 'UTAE_LeoncioPrado', 'UTAE_Tambopata'],
    'val':   ['UTAE_AltoAmazonas'],
    'test':  ['UTAE_Bagua'],
}


# --- Helpers ---

def generar_ventanas(inicio_str, fin_str, dias=15):
    """Non-overlapping 15-day windows. Must match extraction.py for band index alignment."""
    ventanas = []
    fmt   = '%Y-%m-%d'
    fecha = datetime.datetime.strptime(inicio_str, fmt).date()
    fin   = datetime.datetime.strptime(fin_str, fmt).date()
    while fecha < fin:
        siguiente = min(fecha + datetime.timedelta(days=dias), fin)
        ventanas.append((str(fecha), str(siguiente)))
        fecha = siguiente
    return ventanas


def calcular_doys(ventanas):
    fmt  = '%Y-%m-%d'
    doys = []
    for ini, fin in ventanas:
        t_ini  = datetime.datetime.strptime(ini, fmt)
        t_fin  = datetime.datetime.strptime(fin, fmt)
        centro = t_ini + (t_fin - t_ini) / 2
        doys.append(float(centro.timetuple().tm_yday))
    return torch.tensor(doys, dtype=torch.float32)


def normalizar_s1(tensor_s1):
    vmin = S1_VMIN.reshape(1, 3, 1, 1)
    vmax = S1_VMAX.reshape(1, 3, 1, 1)
    return ((tensor_s1 - vmin) / (vmax - vmin + 1e-8)).clamp(0.0, 1.0)


def augmentar_parche(x, y, mascara):
    if random.random() > 0.5:
        x = x.flip(-1); y = y.flip(-1); mascara = mascara.flip(-1)
    if random.random() > 0.5:
        x = x.flip(-2); y = y.flip(-2); mascara = mascara.flip(-2)
    k = random.randint(0, 3)
    if k > 0:
        x       = torch.rot90(x, k, dims=(-2, -1))
        y       = torch.rot90(y.unsqueeze(0),       k, dims=(-2, -1)).squeeze(0)
        mascara = torch.rot90(mascara.unsqueeze(0), k, dims=(-2, -1)).squeeze(0)
    return x, y, mascara


# --- Dataset ---

class UTAEDeforestacionDataset(Dataset):
    """
    Reads UTAE-format GeoTIFF tiles, extracts patches, normalises and optionally augments.

    Split modes:
        'tile'       -- 80/10/10 within each region (all regions present in every split)
        'geografico' -- whole regions per role (measures geographic generalisation)
    """

    def __init__(
        self,
        directorio_raiz,
        split            = 'train',
        patch_size       = PATCH_SIZE,
        stride_train     = 64,      # 50% overlap -- more patches per epoch
        stride_eval      = 128,     # no overlap -- each pixel counted once in metrics
        val_ratio        = 0.10,
        test_ratio       = 0.10,
        augment          = True,
        min_forest_pct   = 0.10,    # skip patches with < 10% forest cover
        semilla          = 42,
        modo_split       = 'tile',
        regiones_incluir = None,
    ):
        assert split in ('train', 'val', 'test')
        assert modo_split in ('tile', 'geografico')

        self.directorio_raiz  = directorio_raiz
        self.split            = split
        self.modo_split       = modo_split
        self.regiones_incluir = regiones_incluir
        self.patch_size       = patch_size
        self.stride          = stride_train if split == 'train' else stride_eval
        self.augment         = augment and (split == 'train')
        self.min_forest_pct  = min_forest_pct

        self.ventanas    = generar_ventanas(FECHA_INICIO, FECHA_FIN, DIAS_VENTANA)
        self.n_ventanas  = len(self.ventanas)
        self.fechas_doy  = calcular_doys(self.ventanas)   # [T] float32
        self.n_bandas_s1 = self.n_ventanas * 3

        tiles_por_region = self._descubrir_tiles()
        tiles_split      = self._dividir_tiles(tiles_por_region, val_ratio, test_ratio, semilla)
        self.parches     = self._construir_parches(tiles_split)

        print(f"[{split.upper():5s}] {len(self.parches):6,} patches  |  "
              f"{len(tiles_split):3} tiles  |  "
              f"regions: {set(r for r, _ in tiles_split)}")

    def _descubrir_tiles(self):
        """Scan UTAE_*/ subfolders. Returns {region_name: [tif_paths]}."""
        nombres_a_buscar = self.regiones_incluir if self.regiones_incluir else NOMBRES_REGIONES
        tiles_por_region = {}
        for nombre in nombres_a_buscar:
            carpeta = os.path.join(self.directorio_raiz, nombre)
            if not os.path.isdir(carpeta):
                print(f"  [warning] folder not found: {carpeta}")
                continue
            tifs = sorted(glob.glob(os.path.join(carpeta, '*.tif')))
            if tifs:
                tiles_por_region[nombre] = tifs
                print(f"  {nombre:30s}: {len(tifs):3} tiles")
            else:
                print(f"  [warning] no .tif files in {carpeta}")
        if not tiles_por_region:
            raise ValueError(f"No tiles found in {self.directorio_raiz}. Check UTAE_*/ subfolders.")
        return tiles_por_region

    def _dividir_tiles(self, tiles_por_region, val_ratio, test_ratio, semilla):
        if self.modo_split == 'geografico':
            # split already encoded in regiones_incluir; just flatten the dict
            return [(nombre, ruta)
                    for nombre, rutas in tiles_por_region.items()
                    for ruta in sorted(rutas)]

        resultado = []
        for nombre_region, rutas in tiles_por_region.items():
            rutas_ord = sorted(rutas)
            # per-region seed: adding new regions doesn't reshuffle existing splits
            rng_local = np.random.default_rng(semilla + hash(nombre_region) % 1000)
            idx       = np.arange(len(rutas_ord))
            rng_local.shuffle(idx)

            n       = len(idx)
            n_test  = max(1, int(n * test_ratio))
            n_val   = max(1, int(n * val_ratio))
            n_train = n - n_val - n_test

            if   self.split == 'train': seleccion = idx[:n_train]
            elif self.split == 'val':   seleccion = idx[n_train : n_train + n_val]
            else:                       seleccion = idx[n_train + n_val:]

            for i in seleccion:
                resultado.append((nombre_region, rutas_ord[i]))
        return resultado

    def _construir_parches(self, tiles):
        """Pre-index valid patch positions. Reads forest mask once per tile to filter."""
        parches = []
        p, s = self.patch_size, self.stride
        for nombre_region, ruta in tiles:
            try:
                with rasterio.open(ruta) as src:
                    h, w     = src.height, src.width
                    idx_mask = self.n_bandas_s1 + 2     # 0-based band index
                    mascara  = src.read(idx_mask + 1).astype(np.float32)  # rasterio is 1-based
            except Exception as e:
                print(f"  [error] could not read {ruta}: {e}")
                continue
            for top in range(0, h - p + 1, s):
                for left in range(0, w - p + 1, s):
                    if mascara[top : top + p, left : left + p].mean() >= self.min_forest_pct:
                        parches.append((nombre_region, ruta, top, left))
        return parches

    def __len__(self):
        return len(self.parches)

    def __getitem__(self, idx):
        nombre_region, ruta, top, left = self.parches[idx]
        p = self.patch_size

        with rasterio.open(ruta) as src:
            ventana = rasterio.windows.Window(left, top, p, p)
            data    = src.read(window=ventana).astype(np.float32)  # [N_bands, H, W]

        s1_flat    = data[:self.n_bandas_s1]          # [T*3, H, W]
        y_np       = data[self.n_bandas_s1]            # [H, W]  Label_RADD
        mascara_np = data[self.n_bandas_s1 + 2]       # [H, W]  Mascara_Bosque

        s1_temporal = s1_flat.reshape(self.n_ventanas, 3, p, p)  # [T, 3, H, W]

        x       = torch.from_numpy(s1_temporal)
        y       = torch.from_numpy(y_np).float()
        mascara = torch.from_numpy(mascara_np).float()

        x = normalizar_s1(x)

        if self.augment:
            x, y, mascara = augmentar_parche(x, y, mascara)

        return {
            'x':       x,                # [T, C, H, W]
            'fechas':  self.fechas_doy,  # [T]
            'y':       y,                # [H, W]
            'mascara': mascara,          # [H, W]
            'region':  nombre_region,
        }


# --- DataLoader factory ---

def crear_dataloaders(
    directorio_raiz,
    batch_size     = 8,
    num_workers    = 4,
    patch_size     = PATCH_SIZE,
    semilla        = 42,
    val_ratio      = 0.10,
    test_ratio     = 0.10,
    min_forest_pct = 0.10,
    balance_clases = True,
    modo_split     = 'geografico',
):
    """Return (train_loader, val_loader, test_loader) ready for training."""
    torch.manual_seed(semilla)
    random.seed(semilla)

    if modo_split == 'geografico':
        regiones_train = SPLIT_GEOGRAFICO['train']
        regiones_val   = SPLIT_GEOGRAFICO['val']
        regiones_test  = SPLIT_GEOGRAFICO['test']
    else:
        regiones_train = regiones_val = regiones_test = None

    print(f"\nLoading dataset  [split: {modo_split}]...")

    ds_train = UTAEDeforestacionDataset(
        directorio_raiz, split='train', patch_size=patch_size,
        augment=True,  val_ratio=val_ratio, test_ratio=test_ratio,
        min_forest_pct=min_forest_pct, semilla=semilla,
        modo_split=modo_split, regiones_incluir=regiones_train,
    )
    ds_val = UTAEDeforestacionDataset(
        directorio_raiz, split='val', patch_size=patch_size,
        augment=False, val_ratio=val_ratio, test_ratio=test_ratio,
        min_forest_pct=min_forest_pct, semilla=semilla,
        modo_split=modo_split, regiones_incluir=regiones_val,
    )
    ds_test = UTAEDeforestacionDataset(
        directorio_raiz, split='test', patch_size=patch_size,
        augment=False, val_ratio=val_ratio, test_ratio=test_ratio,
        min_forest_pct=min_forest_pct, semilla=semilla,
        modo_split=modo_split, regiones_incluir=regiones_test,
    )

    sampler_train = None
    if balance_clases:
        print("Computing patch weights for WeightedRandomSampler...")
        pesos = _calcular_pesos_parches(ds_train)
        sampler_train = WeightedRandomSampler(pesos, len(pesos), replacement=True)

    train_loader = DataLoader(
        ds_train, batch_size=batch_size,
        sampler=sampler_train, shuffle=(sampler_train is None),
        num_workers=num_workers, pin_memory=True, drop_last=True, collate_fn=_collate_fn,
    )
    val_loader = DataLoader(
        ds_val, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=_collate_fn,
    )
    test_loader = DataLoader(
        ds_test, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=_collate_fn,
    )

    total = len(ds_train) + len(ds_val) + len(ds_test)
    print(f"\nTotal: {total:,} patches")
    print(f"  Train : {len(ds_train):,}  ({len(ds_train)/total*100:.0f}%)")
    print(f"  Val   : {len(ds_val):,}  ({len(ds_val)/total*100:.0f}%)")
    print(f"  Test  : {len(ds_test):,}  ({len(ds_test)/total*100:.0f}%)")

    return train_loader, val_loader, test_loader


def _calcular_pesos_parches(dataset):
    """
    Weight patches by their RADD deforestation fraction.
    w = 1 + ratio * 20 so a 5%-deforested patch is 2x as likely as a clean one.
    """
    pesos = []
    for i in range(len(dataset)):
        nombre_region, ruta, top, left = dataset.parches[i]
        p = dataset.patch_size
        try:
            with rasterio.open(ruta) as src:
                ventana  = rasterio.windows.Window(left, top, p, p)
                idx_radd = dataset.n_bandas_s1 + 1   # 1-based for rasterio
                label    = src.read(idx_radd, window=ventana).astype(np.float32)
            ratio_defor = float(label.mean())
        except Exception:
            ratio_defor = 0.0
        pesos.append(1.0 + ratio_defor * 20.0)
    return torch.tensor(pesos, dtype=torch.float32)


def _collate_fn(batch):
    """Stack tensors; pass region names as a list (strings can't be torch.stacked)."""
    return {
        'x':       torch.stack([b['x']       for b in batch]),
        'fechas':  torch.stack([b['fechas']  for b in batch]),
        'y':       torch.stack([b['y']       for b in batch]),
        'mascara': torch.stack([b['mascara'] for b in batch]),
        'region':  [b['region'] for b in batch],
    }


if __name__ == '__main__':
    DIRECTORIO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

    print("=" * 60)
    print("UTAEDeforestacionDataset -- smoke test")
    print(f"Directory : {DIRECTORIO}")
    print(f"Windows   : {len(generar_ventanas(FECHA_INICIO, FECHA_FIN))}")
    print(f"Patch size: {PATCH_SIZE}x{PATCH_SIZE} px")
    print(f"Geographic split: {SPLIT_GEOGRAFICO}")
    print("=" * 60)

    try:
        train_loader, val_loader, test_loader = crear_dataloaders(
            directorio_raiz=DIRECTORIO,
            batch_size=4, num_workers=0,
            balance_clases=True, modo_split='geografico',
        )

        batch = next(iter(train_loader))
        B = batch['x'].shape[0]
        T = batch['x'].shape[1]
        C = batch['x'].shape[2]
        H = batch['x'].shape[3]

        print("\nTrain batch:")
        print(f"  x       : {tuple(batch['x'].shape)}  [B={B}, T={T}, C={C}, H=W={H}]")
        print(f"  fechas  : {tuple(batch['fechas'].shape)}  range [{batch['fechas'].min():.0f}, {batch['fechas'].max():.0f}] DOY")
        print(f"  y       : {tuple(batch['y'].shape)}  pos={batch['y'].mean():.3f}")
        print(f"  mascara : {tuple(batch['mascara'].shape)}  mean={batch['mascara'].mean():.2f}")
        print(f"  regions : {batch['region']}")
        print(f"  x range : [{batch['x'].min():.3f}, {batch['x'].max():.3f}]  (expected [0, 1])")

        val_batch = next(iter(val_loader))
        print(f"\nVal batch   x: {tuple(val_batch['x'].shape)}")
        print(f"\nUTAE format: x[B,T,C,H,W], dates[B,T] -> pred[B,1,H,W]")

    except FileNotFoundError:
        print(f"\ndata/ not found at {DIRECTORIO}")
        print("Run extraction.py to generate tiles, place them in data/UTAE_<Region>/")
    except Exception as e:
        print(f"\nError: {e}")
        raise
