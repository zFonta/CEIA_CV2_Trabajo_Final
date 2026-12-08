# -*- coding: utf-8 -*-
"""Funciones reutilizables de entrenamiento para Etapas 1, 2 y 3."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Union

from ultralytics import YOLO

from src.utils import RESULTS_DIR, RUNS_DIR, WEIGHTS_DIR, clear_memory, default_workers, set_global_seed


def train_yolo_experiment(
    run_id: str,
    model_source: str,
    data_yaml: Union[str, Path],
    pretrained: bool = True,
    epochs: int = 200,
    patience: int = 15,
    batch: int = 16,
    imgsz: int = 640,
    seed: int = 42,
    device: Union[int, str] = 0,
    subfolder: str = "baselines",
    extra_params: Dict[str, Any] | None = None,
    skip_if_exists: bool = True,
) -> Path:
    """
    Entrena un experimento YOLOv11 bajo protocolo controlado y respalda tanto
    `best.pt` como `results.csv` dentro de `weights/` y `results/history/`.
    """
    project_dir = RUNS_DIR / subfolder
    weights_out_dir = WEIGHTS_DIR / subfolder
    history_out_dir = RESULTS_DIR / "history"
    weights_out_dir.mkdir(parents=True, exist_ok=True)
    history_out_dir.mkdir(parents=True, exist_ok=True)

    saved_best = weights_out_dir / f"{run_id}_best.pt"
    if skip_if_exists and saved_best.is_file():
        print(f"[SKIP] {run_id}: ya existe peso entrenado en {saved_best}")
        return saved_best

    clear_memory()
    set_global_seed(seed)

    print(f"\n{'=' * 72}")
    print(f"[TRAIN] Iniciando '{run_id}' | modelo={model_source} | pretrained={pretrained}")
    print(f"{'=' * 72}")

    model = YOLO(model_source)
    train_kwargs: Dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": epochs,
        "patience": patience,
        "batch": batch,
        "imgsz": imgsz,
        "seed": seed,
        "deterministic": True,
        "pretrained": pretrained,
        "optimizer": "auto",
        "device": device,
        "workers": default_workers(train=True),
        "project": str(project_dir),
        "name": run_id,
        "exist_ok": True,
        "plots": True,
    }
    if extra_params:
        train_kwargs.update(extra_params)

    model.train(**train_kwargs)

    run_dir = project_dir / run_id
    best_pt = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"

    if best_pt.is_file():
        shutil.copy2(best_pt, saved_best)
    if results_csv.is_file():
        shutil.copy2(results_csv, history_out_dir / f"{run_id}_results.csv")

    del model
    clear_memory()
    print(f"[OK] Entrenamiento finalizado: {saved_best}")
    return saved_best
