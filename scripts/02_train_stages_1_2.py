#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paso 2 — Entrenamiento reproducible de Etapa 1 (Escalas) y Etapa 2 (Fine-Tuning vs. Random Init.).

Ejemplos:
    python scripts/02_train_stages_1_2.py --stage 1 --models yolo11n yolo11s
    python scripts/02_train_stages_1_2.py --stage 2
    python scripts/02_train_stages_1_2.py --stage both --epochs 200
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

    parser = argparse.ArgumentParser(description="Entrena Etapa 1 (5 escalas) y/o Etapa 2 (Fine-Tuning vs. Random Init.).")
    parser.add_argument("--stage", choices=["1", "2", "both"], default="both", help="Etapa experimental a ejecutar.")
    parser.add_argument("--models", nargs="*", default=None, help="Filtrar IDs en Etapa 1 (ej. yolo11n yolo11s).")
    parser.add_argument("--data-dir", type=str, default=None, help="Ruta opcional al dataset Counter-Strike-1.")
    parser.add_argument("--epochs", type=int, default=proj["epochs"], help="Máximo de épocas (default: 200).")
    parser.add_argument("--batch", type=int, default=proj["batch_train"], help="Tamaño de lote en train (default: 16).")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo ('auto', '0', 'cpu').")
    parser.add_argument("--force", action="store_true", help="Reentrenar aunque ya exista el checkpoint best.pt.")
    args = parser.parse_args()

    _, data_yaml = download_dataset_if_needed(target_dir=args.data_dir)
    device = get_device(args.device)

    if args.stage in ("1", "both"):
        for item in cfg["stage1_scales"]:
            if args.models and item["id"] not in args.models:
                continue
            train_yolo_experiment(
                run_id=item["id"],
                model_source=item["weights"],
                data_yaml=data_yaml,
                pretrained=bool(item["pretrained"]),
                epochs=args.epochs,
                patience=proj["patience"],
                batch=args.batch,
                imgsz=proj["imgsz"],
                seed=proj["seed"],
                device=device,
                subfolder="stage1_scales",
                skip_if_exists=not args.force,
            )

    if args.stage in ("2", "both"):
        for item in cfg["stage2_initialization"]:
            train_yolo_experiment(
                run_id=item["id"],
                model_source=item["weights"],
                data_yaml=data_yaml,
                pretrained=bool(item["pretrained"]),
                epochs=args.epochs,
                patience=proj["patience"],
                batch=args.batch,
                imgsz=proj["imgsz"],
                seed=proj["seed"],
                device=device,
                subfolder="stage2_init",
                skip_if_exists=not args.force,
            )


if __name__ == "__main__":
    main()
