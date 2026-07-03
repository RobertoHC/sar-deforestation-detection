"""
plot_history.py — plot training curves from checkpoints/historial.csv

    python plot_history.py
    python plot_history.py --csv checkpoints/historial.csv --out curves.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def leer_csv(ruta):
    with open(ruta, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {ruta}")
    return rows


def columnas_regiones(cols):
    return sorted({c[len('val_f1_'):] for c in cols if c.startswith('val_f1_')})


def plot_history(ruta_csv: Path, ruta_salida: Path):
    rows = leer_csv(ruta_csv)
    cols = list(rows[0].keys())
    regiones = columnas_regiones(cols)

    epocas = [int(r['epoca']) for r in rows]
    train_loss = [float(r['train_loss']) for r in rows]
    val_loss = [float(r['val_loss']) for r in rows]
    val_f1 = [float(r['val_f1']) for r in rows]
    val_recall = [float(r['val_recall']) for r in rows]
    val_prec = [float(r['val_precision']) for r in rows]
    val_iou = [float(r['val_iou']) for r in rows]

    n_cols = 3 if regiones else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4), tight_layout=True)

    # Loss
    ax = axes[0]
    ax.plot(epocas, train_loss, label='train')
    ax.plot(epocas, val_loss, label='val')
    ax.set_title('Loss')
    ax.set_xlabel('Epoch')
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Global val metrics
    ax = axes[1]
    ax.plot(epocas, val_f1, label='F1')
    ax.plot(epocas, val_recall, label='Recall')
    ax.plot(epocas, val_prec, label='Precision')
    ax.plot(epocas, val_iou, label='IoU', linestyle='--')
    best_ep = epocas[int(np.argmax(val_f1))]
    ax.axvline(best_ep, color='gray', linestyle=':', linewidth=0.8)
    ax.set_title('Val metrics (global)')
    ax.set_xlabel('Epoch')
    ax.set_ylim(0, 1)
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Per-region F1
    if regiones:
        ax = axes[2]
        for r in regiones:
            f1_r = [float(row.get(f'val_f1_{r}', 0)) for row in rows]
            ax.plot(epocas, f1_r, label=r)
        ax.set_title('Val F1 by region')
        ax.set_xlabel('Epoch')
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.savefig(ruta_salida, dpi=150)
    print(f"Saved: {ruta_salida}")
    plt.close(fig)


def parsear_args():
    p = argparse.ArgumentParser(description='Plot UTAE training history')
    p.add_argument('--csv', default='checkpoints/historial.csv')
    p.add_argument('--out', default=None, help='Output PNG (default: next to CSV)')
    return p.parse_args()


if __name__ == '__main__':
    args = parsear_args()
    ruta_csv = Path(args.csv)
    ruta_salida = Path(args.out) if args.out else ruta_csv.with_suffix('.png')
    plot_history(ruta_csv, ruta_salida)
