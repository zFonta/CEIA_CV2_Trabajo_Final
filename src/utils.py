# -*- coding: utf-8 -*-
"""Utilidades transversales: rutas del proyecto, configuración YAML, semillas y hardware."""

from __future__ import annotations

import gc
import os
import random
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch
import yaml

# Raíz del proyecto factorizado (independiente del directorio desde donde se invoque Python)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiments.yaml"
DATA_DIR = PROJECT_ROOT / "data"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

WINNER_WEIGHTS_DEFAULT = WEIGHTS_DIR / "yolo11s_escala_fov_best.pt"


def load_config(config_path: Union[str, Path] = CONFIG_PATH) -> Dict[str, Any]:
    """Carga el archivo YAML de configuración experimental."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_global_seed(seed: int = 42) -> None:
    """Fija semilla determinística en Python, NumPy y PyTorch (CPU/CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(requested: str = "auto") -> Union[int, str]:
    """Devuelve el dispositivo óptimo disponible (0 para GPU CUDA o 'cpu')."""
    if requested != "auto":
        if requested.isdigit():
            return int(requested)
        return requested
    return 0 if torch.cuda.is_available() else "cpu"


def default_workers(train: bool = True) -> int:
    """Evita bloqueos de multiprocesamiento en Windows y aprovecha hilos en Linux/Colab."""
    if os.name == "nt":
        return 2 if train else 0
    return 4 if train else 2


def clear_memory() -> None:
    """Libera memoria RAM y caché de VRAM entre corridas."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_env_key(key_name: str = "ROBOFLOW_API_KEY") -> str | None:
    """Busca una variable en el entorno o en archivos .env locales."""
    val = os.environ.get(key_name)
    if val:
        return val.strip()

    candidates = [
        PROJECT_ROOT / ".env",
        PROJECT_ROOT.parent / ".env",
        Path.cwd() / ".env",
    ]
    for env_file in candidates:
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line.startswith(f"{key_name}="):
                    parsed = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if parsed and parsed != "tu_api_key_aqui":
                        return parsed
    return None
