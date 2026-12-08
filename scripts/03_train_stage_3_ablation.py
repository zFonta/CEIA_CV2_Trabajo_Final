#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paso 3 — Estudio de Ablación de Aumentación de Datos sobre YOLOv11s (Etapa 3).

Ejemplos:
    python scripts/03_train_stage_3_ablation.py --strategies aug_escala
    python scripts/03_train_stage_3_ablation.py --strategies aug_escala aug_geometria
    python scripts/03_train_stage_3_ablation.py   # Ejecuta las 7 variantes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import download_dataset_if_needed
from src.trainer import train_yolo_experiment
from src.utils import get_device, load_config


def main() -> None:
    cfg = load_config()
    proj = cfg["project"]
    s3_cfg = cfg["stage3_augmentations"]
    all_keys = list(s3_cfg["strategies"].keys())

    parser = argparse.ArgumentParser(description="Entrena las estrategias de aumentación de datos (Etapa 3).")
    parser.add_argument("--strategies", nargs="*", default=all_keys, choices=all_keys, help="Estrategias a entrenar.")
    parser.add_argument("--data-dir", type=str, default=None, help="Ruta opcional al dataset Counter-Strike-1.")
    parser.add_argument("--epochs", type=int, default=proj["epochs"], help="Máximo de épocas (default: 200).")
    parser.add_argument("--batch", type=int, default=proj["batch_train"], help="Tamaño de lote en train (default: 16).")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo ('auto', '0', 'cpu').")
    parser.add_argument("--force", action="store_true", help="Reentrenar aunque ya exista el checkpoint best.pt.")
    args = parser.parse_args()

    _, data_yaml = download_dataset_if_needed(target_dir=args.data_dir)
    device = get_device(args.device)

    for exp_id in args.strategies:
        exp_info = s3_cfg["strategies"][exp_id]
        train_yolo_experiment(
            run_id=exp_id,
            model_source=s3_cfg["base_model"],
            data_yaml=data_yaml,
            pretrained=True,
            epochs=args.epochs,
            patience=proj["patience"],
            batch=args.batch,
            imgsz=proj["imgsz"],
            seed=proj["seed"],
            device=device,
            subfolder="stage3_ablation",
            extra_params=exp_info["params"],
            skip_if_exists=not args.force,
        )


if __name__ == "__main__":
    main()
