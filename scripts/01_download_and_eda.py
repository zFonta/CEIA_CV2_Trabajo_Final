#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paso 1 — Descarga / verificación del dataset y Análisis Exploratorio (EDA).

Uso:
    python scripts/01_download_and_eda.py
    python scripts/01_download_and_eda.py --data-dir ./data/Counter-Strike-1 --api-key TU_KEY
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import compute_eda_summary, download_dataset_if_needed
from src.plots import plot_fig1_eda
from src.utils import OUTPUTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga/verifica el dataset de Counter-Strike y ejecuta el EDA.")
    parser.add_argument("--data-dir", type=str, default=None, help="Ruta opcional a la carpeta Counter-Strike-1.")
    parser.add_argument("--api-key", type=str, default=None, help="API Key de Roboflow (si aún no está descargado).")
    args = parser.parse_args()

    ds_dir, portable_yaml = download_dataset_if_needed(target_dir=args.data_dir, api_key=args.api_key)
    summary = compute_eda_summary(ds_dir)

    print("\n" + "=" * 72)
    print("RESUMEN DE INTEGRIDAD Y BALANCE DEL DATASET (Counter-Strike v1)")
    print("=" * 72)
    print(f"{'Partición':<14} {'Imágenes':>10} {'CT (cls 0)':>12} {'T (cls 1)':>12} {'Total Cajas':>13} {' % CT':>8}")
    print("-" * 72)

    tot_imgs, tot_ct, tot_t, tot_corrupt, tot_empty = 0, 0, 0, 0, 0
    for split_name, st in summary.items():
        pct_ct = (st["ct"] / st["total_boxes"] * 100.0) if st["total_boxes"] > 0 else 0.0
        print(f"{split_name:<14} {st['images']:>10d} {st['ct']:>12d} {st['t']:>12d} {st['total_boxes']:>13d} {pct_ct:>7.1f}%")
        tot_imgs += st["images"]
        tot_ct += st["ct"]
        tot_t += st["t"]
        tot_corrupt += st["corrupt_labels"]
        tot_empty += st["empty_images"]

    tot_boxes = tot_ct + tot_t
    density = tot_boxes / tot_imgs if tot_imgs > 0 else 0.0
    pct_ct_all = (tot_ct / tot_boxes * 100.0) if tot_boxes > 0 else 0.0
    print("-" * 72)
    print(f"{'TOTAL':<14} {tot_imgs:>10d} {tot_ct:>12d} {tot_t:>12d} {tot_boxes:>13d} {pct_ct_all:>7.1f}%")
    print(f"\nDensidad media: {density:.2f} jugadores/imagen | Imágenes vacías: {tot_empty} | Etiquetas corruptas: {tot_corrupt}")
    print(f"YAML portable generado en: {portable_yaml}")

    fig_dir = OUTPUTS_DIR / "figures"
    plot_fig1_eda(ds_dir, fig_dir)
    print(f"[OK] Figura 1 guardada en: {fig_dir}")


if __name__ == "__main__":
    main()
