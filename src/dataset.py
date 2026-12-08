# -*- coding: utf-8 -*-
"""Descarga reproducible, normalización de data.yaml y análisis exploratorio (EDA)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import yaml

from src.utils import DATA_DIR, PROJECT_ROOT, load_config, load_env_key


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def resolve_dataset_dir(custom_dir: str | Path | None = None) -> Path:
    """
    Ubica la carpeta del dataset buscando en orden:
      1) Ruta pasada explícitamente por CLI (--data-dir)
      2) Factorizado/data/Counter-Strike-1
      3) ../Counter-Strike-1 (si ya fue descargado en la raíz del repositorio)
    """
    if custom_dir is not None:
        return Path(custom_dir).resolve()

    local_inside = DATA_DIR / "Counter-Strike-1"
    if (local_inside / "data.yaml").is_file():
        return local_inside

    sibling = PROJECT_ROOT.parent / "Counter-Strike-1"
    if (sibling / "data.yaml").is_file():
        return sibling

    return local_inside


def ensure_portable_data_yaml(dataset_dir: Path) -> Path:
    """
    Genera un archivo `data_portable.yaml` con rutas absolutas válidas en el
    sistema actual (Windows, Linux, macOS o Google Colab), evitando fallos por
    rutas relativas heredadas de Roboflow (`../train/images`).
    """
    raw_yaml = dataset_dir / "data.yaml"
    if not raw_yaml.is_file():
        raise FileNotFoundError(f"No se encontró data.yaml en: {dataset_dir}")

    info = yaml.safe_load(raw_yaml.read_text(encoding="utf-8")) or {}
    val_subdir = "valid" if (dataset_dir / "valid" / "images").is_dir() else "val"

    portable = {
        "path": str(dataset_dir.resolve()),
        "train": "train/images",
        "val": f"{val_subdir}/images",
        "test": "test/images",
        "nc": info.get("nc", 2),
        "names": info.get("names", ["ct", "t"]),
    }
    out_yaml = dataset_dir / "data_portable.yaml"
    out_yaml.write_text(yaml.safe_dump(portable, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_yaml


def download_dataset_if_needed(
    target_dir: str | Path | None = None,
    api_key: str | None = None,
) -> Tuple[Path, Path]:
    """Descarga el dataset desde Roboflow v1 si aún no está presente en disco."""
    cfg = load_config()["dataset"]
    ds_dir = resolve_dataset_dir(target_dir)

    if (ds_dir / "data.yaml").is_file():
        print(f"[OK] Dataset detectado en: {ds_dir}")
        return ds_dir, ensure_portable_data_yaml(ds_dir)

    key = api_key or load_env_key("ROBOFLOW_API_KEY")
    if not key:
        raise RuntimeError(
            "No se encontró el dataset local ni la variable ROBOFLOW_API_KEY.\n"
            "Opciones para obtenerlo:\n"
            "  1) Definir ROBOFLOW_API_KEY en un archivo .env (ver .env.example) o pasar --api-key.\n"
            f"  2) Descargarlo en formato YOLOv11 desde {cfg['public_url']} "
            f"y descomprimirlo en: {DATA_DIR / 'Counter-Strike-1'}"
        )

    from roboflow import Roboflow

    ds_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Descargando dataset Roboflow ({cfg['roboflow_workspace']}/{cfg['roboflow_project']} v{cfg['roboflow_version']})...")
    rf = Roboflow(api_key=key)
    project = rf.workspace(cfg["roboflow_workspace"]).project(cfg["roboflow_project"])
    project.version(int(cfg["roboflow_version"])).download(cfg["roboflow_format"], location=str(ds_dir))

    return ds_dir, ensure_portable_data_yaml(ds_dir)


def compute_eda_summary(dataset_dir: Path) -> Dict[str, Dict[str, int]]:
    """Audita imágenes, cajas por clase (CT=0, T=1), imágenes vacías y etiquetas corruptas."""
    val_folder = "valid" if (dataset_dir / "valid").is_dir() else "val"
    splits = [("Train", "train"), ("Validation", val_folder), ("Test", "test")]

    summary: Dict[str, Dict[str, int]] = {}
    for split_label, folder in splits:
        img_dir = dataset_dir / folder / "images"
        lbl_dir = dataset_dir / folder / "labels"

        imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS] if img_dir.is_dir() else []
        ct_count, t_count, empty_imgs, corrupt_lines = 0, 0, 0, 0

        if lbl_dir.is_dir():
            for lp in sorted(lbl_dir.glob("*.txt")):
                lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not lines:
                    empty_imgs += 1
                    continue
                for ln in lines:
                    parts = ln.split()
                    if len(parts) != 5:
                        corrupt_lines += 1
                        continue
                    try:
                        cls_id = int(parts[0])
                        coords = [float(x) for x in parts[1:]]
                    except ValueError:
                        corrupt_lines += 1
                        continue
                    if any(c < 0.0 or c > 1.0 for c in coords):
                        corrupt_lines += 1
                    if cls_id == 0:
                        ct_count += 1
                    elif cls_id == 1:
                        t_count += 1

        summary[split_label] = {
            "images": len(imgs),
            "ct": ct_count,
            "t": t_count,
            "total_boxes": ct_count + t_count,
            "empty_images": empty_imgs,
            "corrupt_labels": corrupt_lines,
        }
    return summary
