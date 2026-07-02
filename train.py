"""
train.py — UTAE training loop for Peruvian Amazon deforestation detection.

Usage:
    python train.py                       # default config
    python train.py --variant ligero      # small model for fast iteration
    python train.py --resume              # resume from checkpoints/ultimo_modelo.pt
    python train.py --batch 2            # for GPUs with <=8 GB VRAM

Options:
    --data        DIR   folder containing UTAE_*/        (default: ./data)
    --checkpoints DIR   output folder for weights        (default: ./checkpoints)
    --variant     STR   ligero | base | grande           (default: base)
    --epochs      N     max epochs                       (default: 60)
    --batch       N     batch size                       (default: 4)
    --lr          F     initial learning rate            (default: 3e-4)
    --workers     N     DataLoader workers               (default: 4)
    --patience    N     early stopping patience          (default: 12)
    --split-mode  STR   tile | geografico                (default: geografico)
    --resume            resume from last checkpoint

Outputs in --checkpoints/:
    mejor_modelo.pt    -- best weights by val F1
    ultimo_modelo.pt   -- latest weights (for resuming)
    historial.csv      -- per-epoch metrics
"""

import sys
import csv
import time
import argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

from model import crear_utae, contar_parametros
from dataset import crear_dataloaders, SPLIT_GEOGRAFICO, NOMBRES_REGIONES

ALPHA_FOCAL = 0.75
GAMMA_FOCAL = 2.0
UMBRAL      = 0.5


class FocalLoss(nn.Module):
    """Binary Focal Loss (Lin et al. 2017). Returns per-pixel loss [B, H, W] unreduced."""

    def __init__(self, alpha: float = ALPHA_FOCAL, gamma: float = GAMMA_FOCAL):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """logits [B, H, W], targets [B, H, W] -> per-pixel focal loss [B, H, W]"""
        bce   = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t   = torch.sigmoid(logits) * targets + (1 - torch.sigmoid(logits)) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return alpha_t * (1 - p_t) ** self.gamma * bce


class AccumuladorMetricas:
    """
    Accumulates pixel-level TP/FP/FN per region across an epoch, then computes metrics.

    Accumulating over the full epoch (not averaging per-batch F1s) is correct for
    imbalanced datasets — small batches with few positives would otherwise dominate.
    Key '__global__' holds combined stats across all regions.
    """

    GLOBAL = '__global__'

    def __init__(self):
        self.reset()

    def reset(self):
        self._tp       = defaultdict(float)
        self._fp       = defaultdict(float)
        self._fn       = defaultdict(float)
        self._loss_sum = 0.0
        self._n        = 0

    def actualizar(
        self,
        logits:   torch.Tensor,   # [B, H, W]
        targets:  torch.Tensor,   # [B, H, W]
        mascaras: torch.Tensor,   # [B, H, W]
        regiones: list,
        loss_val: float,
    ):
        preds = (torch.sigmoid(logits.detach()) >= UMBRAL).float()
        self._loss_sum += loss_val
        self._n        += 1

        for b, region in enumerate(regiones):
            m = mascaras[b].bool()   # evaluate only inside primary forest
            p = preds[b][m]
            t = targets[b][m]

            tp = float((p * t).sum())
            fp = float((p * (1 - t)).sum())
            fn = float(((1 - p) * t).sum())

            for key in (region, self.GLOBAL):
                self._tp[key] += tp
                self._fp[key] += fp
                self._fn[key] += fn

    def calcular(self) -> dict:
        """Compute F1, recall, precision and IoU from accumulated TP/FP/FN."""
        out = {}
        for region in self._tp:
            tp = self._tp[region]
            fp = self._fp[region]
            fn = self._fn[region]
            prec   = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1     = 2 * prec * recall / (prec + recall + 1e-8)
            iou    = tp / (tp + fp + fn + 1e-8)
            out[region] = {
                'f1': f1, 'precision': prec, 'recall': recall, 'iou': iou,
                'tp': int(tp), 'fp': int(fp), 'fn': int(fn),
            }
        out['loss'] = self._loss_sum / max(self._n, 1)
        return out



def entrenar_epoca(modelo, loader, criterio, optimizer, scaler, device):
    """One training epoch with fp16 mixed precision (autocast + GradScaler)."""
    modelo.train()
    accum = AccumuladorMetricas()

    for batch in loader:
        x        = batch['x'].to(device, non_blocking=True)         # [B, T, C, H, W]
        doys     = batch['fechas'].round().long().to(device)         # float32 -> long for nn.Embedding
        y        = batch['y'].to(device, non_blocking=True)          # [B, H, W]
        mascara  = batch['mascara'].to(device, non_blocking=True)    # [B, H, W]
        regiones = batch['region']

        optimizer.zero_grad(set_to_none=True)

        with autocast(device.type):
            logits   = modelo(x, doys).squeeze(1)      # [B, H, W]
            loss_pix = criterio(logits, y)              # [B, H, W] per-pixel, unreduced
            m_bool   = mascara.bool()
            # average only over forest pixels — non-forest adds no deforestation signal
            loss = loss_pix[m_bool].mean() if m_bool.any() else loss_pix.mean()

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        accum.actualizar(logits, y, mascara, regiones, loss.item())

    return accum.calcular()


def validar_epoca(modelo, loader, criterio, device):
    """Evaluate on val or test set. Returns zero metrics for empty datasets (tile-split edge case)."""
    if len(loader.dataset) == 0:
        return {
            'loss': float('nan'),
            AccumuladorMetricas.GLOBAL: {
                'f1': 0.0, 'recall': 0.0, 'precision': 0.0, 'iou': 0.0,
                'tp': 0, 'fp': 0, 'fn': 0
            }
        }

    modelo.eval()
    accum = AccumuladorMetricas()

    with torch.no_grad():
        for batch in loader:
            x        = batch['x'].to(device, non_blocking=True)
            doys     = batch['fechas'].round().long().to(device)
            y        = batch['y'].to(device, non_blocking=True)
            mascara  = batch['mascara'].to(device, non_blocking=True)
            regiones = batch['region']

            with autocast(device.type):
                logits   = modelo(x, doys).squeeze(1)
                loss_pix = criterio(logits, y)
                m_bool   = mascara.bool()
                loss     = loss_pix[m_bool].mean() if m_bool.any() else loss_pix.mean()

            accum.actualizar(logits, y, mascara, regiones, loss.item())

    return accum.calcular()



def guardar_checkpoint(ruta, modelo, optimizer, scaler, scheduler, epoca, mejor_f1, args):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'epoca':     epoca,
        'mejor_f1':  mejor_f1,
        'modelo':    modelo.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler':    scaler.state_dict(),
        'scheduler': scheduler.state_dict(),
        'args':      vars(args),
    }, ruta)


def cargar_checkpoint(ruta, modelo, optimizer=None, scaler=None, scheduler=None, device='cpu'):
    ckpt = torch.load(ruta, map_location=device)
    modelo.load_state_dict(ckpt['modelo'])
    if optimizer  and 'optimizer'  in ckpt: optimizer.load_state_dict(ckpt['optimizer'])
    if scaler     and 'scaler'     in ckpt: scaler.load_state_dict(ckpt['scaler'])
    if scheduler  and 'scheduler'  in ckpt: scheduler.load_state_dict(ckpt['scheduler'])
    return ckpt.get('epoca', 0), ckpt.get('mejor_f1', 0.0)



def _fmt(m: dict) -> str:
    return (f"F1={m['f1']:.3f}  Recall={m['recall']:.3f}  "
            f"Prec={m['precision']:.3f}  IoU={m['iou']:.3f}")


def imprimir_epoca(epoca, total_epocas, m_train, m_val, nuevo_mejor, lr):
    g = AccumuladorMetricas.GLOBAL
    print(
        f"Epoch {epoca+1:3d}/{total_epocas}"
        f"  lr={lr:.2e}"
        f"  |  Train loss={m_train['loss']:.4f}"
        f"  |  Val  loss={m_val['loss']:.4f}  {_fmt(m_val[g])}"
        + ("  ★" if nuevo_mejor else "")
    )
    regiones_val = [k for k in m_val if k not in (g, 'loss')]
    if regiones_val:
        for r in sorted(regiones_val):
            print(f"         -- {r:30s}  {_fmt(m_val[r])}")


def inicializar_csv(ruta_csv: Path, regiones_val: list):
    if ruta_csv.exists():
        return
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = ['epoca', 'lr', 'train_loss', 'val_loss', 'val_f1', 'val_recall', 'val_precision', 'val_iou']
    for r in sorted(regiones_val):
        cols += [f'val_f1_{r}', f'val_recall_{r}']
    with open(ruta_csv, 'w', newline='') as f:
        csv.writer(f).writerow(cols)


def escribir_csv(ruta_csv: Path, epoca, lr, m_train, m_val):
    g  = AccumuladorMetricas.GLOBAL
    gm = m_val[g]
    fila = [
        epoca + 1, f'{lr:.2e}',
        f"{m_train['loss']:.6f}", f"{m_val['loss']:.6f}",
        f"{gm['f1']:.6f}", f"{gm['recall']:.6f}",
        f"{gm['precision']:.6f}", f"{gm['iou']:.6f}",
    ]
    regiones_val = [k for k in m_val if k not in (g, 'loss')]
    for r in sorted(regiones_val):
        rm = m_val.get(r, {'f1': 0.0, 'recall': 0.0})
        fila += [f"{rm['f1']:.6f}", f"{rm['recall']:.6f}"]
    with open(ruta_csv, 'a', newline='') as f:
        csv.writer(f).writerow(fila)



def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}  "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    modelo = crear_utae(args.variant).to(device)
    print(f"\nUTAE-{args.variant}: {contar_parametros(modelo)}")

    optimizer = torch.optim.AdamW(
        modelo.parameters(),
        lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.999),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6,
    )
    scaler   = GradScaler(device.type)
    criterio = FocalLoss(alpha=ALPHA_FOCAL, gamma=GAMMA_FOCAL).to(device)

    train_loader, val_loader, test_loader = crear_dataloaders(
        directorio_raiz=args.data,
        batch_size=args.batch,
        num_workers=args.workers,
        balance_clases=True,
        modo_split=args.split_mode,
    )

    ruta_ultimo = Path(args.checkpoints) / 'ultimo_modelo.pt'
    ruta_mejor  = Path(args.checkpoints) / 'mejor_modelo.pt'
    ruta_csv    = Path(args.checkpoints) / 'historial.csv'

    epoca_inicio = 0
    mejor_f1     = 0.0

    if args.resume and ruta_ultimo.exists():
        epoca_inicio, mejor_f1 = cargar_checkpoint(
            ruta_ultimo, modelo, optimizer, scaler, scheduler, device=device
        )
        print(f"Resuming from epoch {epoca_inicio + 1}  (best val F1={mejor_f1:.4f})")
    elif args.resume:
        print(f"No checkpoint at {ruta_ultimo} -- starting from scratch")

    regiones_val_conocidas = [k for k in SPLIT_GEOGRAFICO.get('val', [])
                               if args.split_mode == 'geografico']
    if not regiones_val_conocidas:
        regiones_val_conocidas = list(NOMBRES_REGIONES)
    inicializar_csv(ruta_csv, regiones_val_conocidas)

    print(f"\n{'='*70}")
    print(f"Training: {args.epochs} epochs  |  batch={args.batch}  |  "
          f"lr={args.lr}  |  split={args.split_mode}")
    print(f"{'='*70}\n")

    sin_mejora = 0
    t_inicio   = time.time()

    for epoca in range(epoca_inicio, args.epochs):
        t_ep    = time.time()
        m_train = entrenar_epoca(modelo, train_loader, criterio, optimizer, scaler, device)
        m_val   = validar_epoca(modelo, val_loader, criterio, device)
        scheduler.step()

        val_f1      = m_val[AccumuladorMetricas.GLOBAL]['f1']
        nuevo_mejor = val_f1 > mejor_f1
        if nuevo_mejor:
            mejor_f1   = val_f1
            sin_mejora = 0
            guardar_checkpoint(ruta_mejor, modelo, optimizer, scaler, scheduler, epoca, mejor_f1, args)
        else:
            sin_mejora += 1

        guardar_checkpoint(ruta_ultimo, modelo, optimizer, scaler, scheduler, epoca, mejor_f1, args)

        lr_actual = optimizer.param_groups[0]['lr']
        imprimir_epoca(epoca, args.epochs, m_train, m_val, nuevo_mejor, lr_actual)
        escribir_csv(ruta_csv, epoca, lr_actual, m_train, m_val)

        seg_ep      = time.time() - t_ep
        seg_total   = time.time() - t_inicio
        epocas_rest = args.epochs - (epoca + 1)
        eta_h       = seg_ep * epocas_rest / 3600
        print(f"         -- {seg_ep:.0f}s/epoch  |  elapsed={seg_total/60:.1f}min  |  ETA~{eta_h:.1f}h\n")

        if sin_mejora >= args.patience:
            print(f"Early stopping: {args.patience} epochs without val F1 improvement.")
            break

    print(f"\n{'='*70}")
    print("Final evaluation -- TEST region (Bagua, Amazonas)")
    print("  Loading best model...")
    if ruta_mejor.exists():
        cargar_checkpoint(ruta_mejor, modelo, device=device)
    else:
        print("  [warning] mejor_modelo.pt not found -- using current weights")

    m_test = validar_epoca(modelo, test_loader, criterio, device)
    g      = AccumuladorMetricas.GLOBAL

    print(f"{'='*70}")
    print(f"TEST:  {_fmt(m_test[g])}")
    for r in sorted(k for k in m_test if k not in (g, 'loss')):
        print(f"  {r:30s}  {_fmt(m_test[r])}")
    print(f"\nBest val F1: {mejor_f1:.4f}")
    print(f"Checkpoints: {Path(args.checkpoints).resolve()}/")
    print(f"History CSV: {ruta_csv.resolve()}")
    print(f"{'='*70}\n")


def parsear_args():
    p = argparse.ArgumentParser(description='UTAE training -- Peruvian Amazon deforestation')
    p.add_argument('--data',        default='./data',        help='Folder containing UTAE_*/')
    p.add_argument('--checkpoints', default='./checkpoints', help='Output folder for weights')
    p.add_argument('--variant',     default='base',          choices=['ligero', 'base', 'grande'])
    p.add_argument('--epochs',      default=60,   type=int)
    p.add_argument('--batch',       default=4,    type=int)
    p.add_argument('--lr',          default=3e-4, type=float)
    p.add_argument('--workers',     default=4,    type=int)
    p.add_argument('--patience',    default=12,   type=int,  help='Early stopping patience')
    p.add_argument('--split-mode',  default='geografico',    choices=['tile', 'geografico'],
                   dest='split_mode')
    p.add_argument('--resume',      action='store_true',     help='Resume from last checkpoint')
    return p.parse_args()


if __name__ == '__main__':
    args = parsear_args()
    main(args)
