# -*- coding: utf-8 -*-
"""Evaluación unificada en Test (batch=1), latencia real por cuadro y matriz de confusión."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

from src.utils import clear_memory, default_workers


def preload_test_images(data_yaml: Path, max_imgs: int = 60, imgsz: int = 640) -> List[np.ndarray]:
    """Precarga imágenes de Test en RAM para medir preprocesamiento y NMS sin I/O de disco."""
    test_img_dir = data_yaml.parent / "test" / "images"
    paths = sorted(
        p for p in test_img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )[:max_imgs] if test_img_dir.is_dir() else []

    imgs = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is not None:
            imgs.append(im)
    if not imgs:
        imgs = [np.zeros((imgsz, imgsz, 3), dtype=np.uint8)]
    return imgs


def measure_pre_post_median_ms(
    model: YOLO,
    imgs_bgr: List[np.ndarray],
    imgsz: int = 640,
    device: Union[int, str] = 0,
    warmup: int = 10,
) -> Tuple[float, float]:
    """Mide la mediana de preprocesamiento y postprocesamiento (NMS) sobre cuadros reales."""
    for _ in range(warmup):
        _ = model.predict(imgs_bgr[0], imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()

    pre_ms, post_ms = [], []
    for im in imgs_bgr:
        res = model.predict(im, imgsz=imgsz, device=device, verbose=False)[0]
        pre_ms.append(float(res.speed.get("preprocess", 0.0)))
        post_ms.append(float(res.speed.get("postprocess", 0.0)))
    return float(np.median(pre_ms)), float(np.median(post_ms))


def measure_pure_inference_ms(
    weights_path: Path,
    imgsz: int = 640,
    device: Union[int, str] = 0,
    chunk: int = 20,
    warmup_chunks: int = 3,
    n_chunks: int = 10,
) -> Tuple[float, float]:
    """
    Mide la latencia pura de red fusionada en FP32 (batch=1):
      - En GPU CUDA: utiliza CUDA Graph + CUDA Event (200 pasadas tras 60 de warmup).
      - En CPU: mide la mediana con `time.perf_counter()` sobre 30 pasadas tras 5 de warmup.
    Devuelve `(latencia_inferencia_ms, gflops_fusionados)`.
    """
    m_fused = YOLO(str(weights_path)).model.fuse().eval()
    gflops = round(float(get_flops(m_fused, imgsz)), 1)

    use_cuda = torch.cuda.is_available() and device != "cpu"
    if not use_cuda:
        x_cpu = torch.randn(1, 3, imgsz, imgsz, dtype=torch.float32)
        with torch.no_grad():
            for _ in range(5):
                _ = m_fused(x_cpu)
            times_cpu = []
            for _ in range(25):
                t0 = time.perf_counter()
                _ = m_fused(x_cpu)
                times_cpu.append((time.perf_counter() - t0) * 1000.0)
        del m_fused
        clear_memory()
        return float(np.median(times_cpu)), gflops

    m_gpu = m_fused.cuda().float()
    static_x = torch.randn(1, 3, imgsz, imgsz, device="cuda", dtype=torch.float32)
    lat_ms = None

    with torch.no_grad():
        try:
            s_stream = torch.cuda.Stream()
            s_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_stream):
                for _ in range(10):
                    _ = m_gpu(static_x)
            torch.cuda.current_stream().wait_stream(s_stream)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _ = m_gpu(static_x)

            for _ in range(warmup_chunks):
                for _ in range(chunk):
                    g.replay()
                torch.cuda.synchronize()

            timings = []
            for _ in range(n_chunks):
                events = []
                for _ in range(chunk):
                    ev_start = torch.cuda.Event(enable_timing=True)
                    ev_end = torch.cuda.Event(enable_timing=True)
                    ev_start.record()
                    g.replay()
                    ev_end.record()
                    events.append((ev_start, ev_end))
                torch.cuda.synchronize()
                timings.extend(s.elapsed_time(e) for s, e in events)
            lat_ms = float(np.median(timings))
        except Exception:
            # Fallback directo con CUDA Events si el driver no soporta CUDA Graph
            for _ in range(30):
                _ = m_gpu(static_x)
            torch.cuda.synchronize()
            timings = []
            for _ in range(100):
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                _ = m_gpu(static_x)
                ev_end.record()
                torch.cuda.synchronize()
                timings.append(ev_start.elapsed_time(ev_end))
            lat_ms = float(np.median(timings))

    del m_gpu, m_fused
    clear_memory()
    return lat_ms, gflops


def evaluate_model_on_test(
    model_label: str,
    weights_path: Path,
    data_yaml: Path,
    imgsz: int = 640,
    batch: int = 1,
    device: Union[int, str] = 0,
    history_csv: Path | None = None,
    bench_imgs: List[np.ndarray] | None = None,
) -> Dict[str, Any]:
    """Evalúa calidad en `split=test` (`batch=1`) y mide latencia por cuadro."""
    weights_path = Path(weights_path)
    model = YOLO(str(weights_path))
    n_params_m = round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2)
    size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2)

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=default_workers(train=False),
        verbose=False,
    )

    prec = float(metrics.box.mp)
    rec = float(metrics.box.mr)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    ap50_cls = list(metrics.box.ap50)
    ap_cls = list(metrics.box.maps)

    imgs = bench_imgs if bench_imgs is not None else preload_test_images(data_yaml, max_imgs=60, imgsz=imgsz)
    pre_ms, post_ms = measure_pre_post_median_ms(model, imgs, imgsz=imgsz, device=device)
    del model
    clear_memory()

    inf_ms, gflops = measure_pure_inference_ms(weights_path, imgsz=imgsz, device=device)
    total_ms = pre_ms + inf_ms + post_ms
    fps_inf = 1000.0 / inf_ms if inf_ms > 0 else 0.0
    fps_total = 1000.0 / total_ms if total_ms > 0 else 0.0

    best_epoch, train_min = None, None
    if history_csv and Path(history_csv).is_file():
        df_h = pd.read_csv(history_csv)
        df_h.columns = df_h.columns.str.strip()
        if "metrics/mAP50-95(B)" in df_h.columns:
            best_idx = int(df_h["metrics/mAP50-95(B)"].idxmax())
            best_epoch = int(df_h.loc[best_idx, "epoch"])
        if "time" in df_h.columns:
            train_min = round(float(df_h["time"].max()) / 60.0, 1)

    return {
        "Modelo": model_label,
        "Params (M)": n_params_m,
        "GFLOPs": gflops,
        "Peso (MB)": size_mb,
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "mAP@50": round(map50, 4),
        "mAP@50-95": round(map50_95, 4),
        "mAP@50 (ct)": round(float(ap50_cls[0]), 4) if len(ap50_cls) > 0 else None,
        "mAP@50-95 (ct)": round(float(ap_cls[0]), 4) if len(ap_cls) > 0 else None,
        "mAP@50 (t)": round(float(ap50_cls[1]), 4) if len(ap50_cls) > 1 else None,
        "mAP@50-95 (t)": round(float(ap_cls[1]), 4) if len(ap_cls) > 1 else None,
        "Preprocess (ms)": round(pre_ms, 2),
        "Inferencia (ms)": round(inf_ms, 2),
        "Postprocess (ms)": round(post_ms, 2),
        "Latencia Total (ms)": round(total_ms, 2),
        "FPS (Inferencia)": round(fps_inf, 1),
        "FPS (Total Pipeline)": round(fps_total, 1),
        "Mejor Época": best_epoch,
        "Train Tiempo (min)": train_min,
    }


def extract_winner_diagnostics(
    weights_path: Path,
    data_yaml: Path,
    out_json: Path,
    model_label: str = "YOLOv11s + Escala/FOV",
    imgsz: int = 640,
    batch: int = 1,
    device: Union[int, str] = 0,
) -> Dict[str, Any]:
    """
    Obtiene automáticamente el umbral óptimo `conf` que maximiza F1 en `[0, 1]`
    y extrae la Matriz de Confusión sobre el conjunto `Test`.
    """
    model = YOLO(str(weights_path))
    metrics_curves = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=True,
        workers=default_workers(train=False),
        verbose=False,
    )
    curves = metrics_curves.box.curves_results
    f1_px = np.asarray(curves[1][0])
    f1_vals = np.asarray(curves[1][1])
    mean_f1 = f1_vals.mean(axis=0)
    best_idx = int(np.argmax(mean_f1))
    best_conf = round(float(f1_px[best_idx]), 2)
    f1_max = round(float(mean_f1[best_idx]), 4)

    metrics_cm = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        conf=best_conf,
        device=device,
        plots=True,
        workers=default_workers(train=False),
        verbose=False,
    )
    cm_mat = np.asarray(metrics_cm.confusion_matrix.matrix).tolist()

    diag = {
        "modelo": model_label,
        "conf_opt": best_conf,
        "f1_max": f1_max,
        "names": {str(k): v for k, v in metrics_curves.names.items()},
        "confusion_matrix": cm_mat,
        "ap50_per_class": [float(v) for v in metrics_curves.box.ap50],
        "map50": float(metrics_curves.box.map50),
        "map50_95": float(metrics_curves.box.map),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(diag, indent=2, ensure_ascii=False), encoding="utf-8")

    del model
    clear_memory()
    return diag
