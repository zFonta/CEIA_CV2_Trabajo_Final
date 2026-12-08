#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paso 4 — Evaluación unificada en Test (batch=1) y diagnóstico del modelo ganador.

Por defecto evalúa en vivo el modelo ganador incluido en el repositorio
(`weights/yolo11s_escala_fov_best.pt`) sobre las 368 imágenes de Test,
imprimiendo métricas en %, velocidad (FPS) y matriz de confusión en conf óptimo.

Uso rápido (sin reentrenar):
    python scripts/04_evaluate_benchmark.py

Evaluar un checkpoint específico:
    python scripts/04_evaluate_benchmark.py --weights weights/yolo11s_escala_fov_best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import download_dataset_if_needed
from src.evaluator import evaluate_model_on_test, extract_winner_diagnostics
from src.utils import OUTPUTS_DIR, RESULTS_DIR, WINNER_WEIGHTS_DEFAULT, get_device, load_config


def main() -> None:
    cfg = load_config()
    proj = cfg["project"]

    parser = argparse.ArgumentParser(description="Evalúa el modelo ganador en Test (batch=1) y extrae matriz de confusión.")
    parser.add_argument("--weights", type=str, default=str(WINNER_WEIGHTS_DEFAULT), help="Ruta al archivo .pt a evaluar.")
    parser.add_argument("--label", type=str, default="YOLOv11s + Escala/FOV", help="Nombre descriptivo del modelo.")
    parser.add_argument("--data-dir", type=str, default=None, help="Ruta opcional al dataset Counter-Strike-1.")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo ('auto', '0', 'cpu').")
    parser.add_argument("--update-diag-json", action="store_true", help="Sobrescribe results/ganador_diagnostico.json.")
    args = parser.parse_args()

    weights_path = Path(args.weights).resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de pesos: {weights_path}")

    _, data_yaml = download_dataset_if_needed(target_dir=args.data_dir)
    device = get_device(args.device)
    hw_name = torch.cuda.get_device_name(0) if (torch.cuda.is_available() and device != "cpu") else "CPU"

    print("\n" + "=" * 74)
    print(f"EVALUACIÓN EN TEST (batch=1) | Dispositivo: {hw_name}")
    print(f"Pesos: {weights_path.name}")
    print("=" * 74)

    history_guess = RESULTS_DIR / "history" / "aug_escala_results.csv"
    row = evaluate_model_on_test(
        model_label=args.label,
        weights_path=weights_path,
        data_yaml=data_yaml,
        imgsz=proj["imgsz"],
        batch=proj["batch_eval"],
        device=device,
        history_csv=history_guess if history_guess.is_file() else None,
    )

    out_diag = (RESULTS_DIR / "ganador_diagnostico.json") if args.update_diag_json else (OUTPUTS_DIR / "eval_diagnostico.json")
    diag = extract_winner_diagnostics(
        weights_path=weights_path,
        data_yaml=data_yaml,
        out_json=out_diag,
        model_label=args.label,
        imgsz=proj["imgsz"],
        batch=proj["batch_eval"],
        device=device,
    )

    print("\n--- MÉTRICAS EN TEST (batch = 1) ---")
    print(f"  Precisión          : {row['Precision'] * 100:.2f}%")
    print(f"  Recall             : {row['Recall'] * 100:.2f}%")
    print(f"  F1-Score           : {row['F1-Score'] * 100:.2f}%")
    print(f"  mAP@50             : {row['mAP@50'] * 100:.2f}%  (CT: {row['mAP@50 (ct)'] * 100:.2f}% | T: {row['mAP@50 (t)'] * 100:.2f}%)")
    print(f"  mAP@50-95          : {row['mAP@50-95'] * 100:.2f}%  (CT: {row['mAP@50-95 (ct)'] * 100:.2f}% | T: {row['mAP@50-95 (t)'] * 100:.2f}%)")
    print(f"  Latencia por cuadro: {row['Latencia Total (ms)']:.2f} ms "
          f"(Pre: {row['Preprocess (ms)']:.2f} + Inf: {row['Inferencia (ms)']:.2f} + NMS: {row['Postprocess (ms)']:.2f} ms)")
    print(f"  Velocidad total    : {row['FPS (Total Pipeline)']:.1f} FPS")

    cm = np.array(diag["confusion_matrix"], dtype=int)
    print(f"\n--- MATRIZ DE CONFUSIÓN EN UMBRAL ÓPTIMO (conf = {diag['conf_opt']:.2f}, F1_máx = {diag['f1_max'] * 100:.1f}%) ---")
    print("Filas = Predicción (CT, T, Fondo) | Columnas = Ground Truth (CT, T, Fondo)")
    labels = ["CT", "T", "Fondo"]
    header = f"{'':<10}" + "".join(f"{lbl:>10}" for lbl in labels)
    print(header)
    for r_i, lbl in enumerate(labels):
        vals = "".join(f"{cm[r_i, c_i]:>10d}" for c_i in range(3))
        print(f"{lbl:<10}{vals}")
    print(f"\n[OK] Diagnóstico JSON guardado en: {out_diag}")


if __name__ == "__main__":
    main()
