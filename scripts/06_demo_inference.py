#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paso 6 — Inferencia visual y Demo en Video con el modelo ganador (YOLOv11s + Escala/FOV).

Modos de uso:
  1) Sin argumentos (genera mosaico cualitativo 2x3 + predicciones sobre muestras de Test):
     python scripts/06_demo_inference.py

  2) Sobre un video .mp4 para la defensa en vivo (con recorte automático de barras
     verticales borrosas si el clip viene en 9:16, cajas CT azul / T rojo y HUD de FPS):
     python scripts/06_demo_inference.py --source video1.mp4

  3) Sobre una imagen o carpeta propia:
     python scripts/06_demo_inference.py --source mis_capturas/
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import IMAGE_EXTS, download_dataset_if_needed
from src.utils import OUTPUTS_DIR, WINNER_WEIGHTS_DEFAULT, get_device, load_config

# Colores BGR coherentes con el paper: CT = Azul (#1f5a99), T = Rojo (#c0392b)
CLASS_COLORS_BGR = {
    0: (153, 90, 31),
    1: (43, 57, 192),
}
CLASS_LABELS = {0: "CT", 1: "T"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def detect_letterbox_crop_16x9(cap: cv2.VideoCapture, w: int, h: int, total_frames: int) -> Optional[Tuple[int, int]]:
    """
    Si el video está en formato vertical (h > w, ej. 720x1280 Shorts/TikTok) con barras
    borrosas o negras arriba y abajo, detecta automáticamente la franja activa 16:9.
    """
    if h <= w:
        return None

    laps = []
    n_samples = min(10, max(1, total_frames))
    step = max(1, total_frames // n_samples)
    for f_idx in range(0, total_frames, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, fr = cap.read()
        if ok:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(float)
            laps.append(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_64F)), axis=1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if not laps:
        return None

    avg_lap = np.mean(laps, axis=0)
    active = np.where(avg_lap > 6.0)[0]
    if len(active) < int(w * 0.45):
        return None

    y0, y1 = int(active[0]), int(active[-1])
    # Ajustar exactamente a proporción 16:9 centrada en la región activa
    target_h = int(round(w * 9 / 16))
    if target_h % 2 == 1:
        target_h += 1
    yc = (y0 + y1) // 2
    cy0 = max(0, min(h - target_h, yc - target_h // 2))
    cy1 = cy0 + target_h
    return cy0, cy1


def draw_detections(
    frame_bgr: np.ndarray,
    result,
    scale_xy: Tuple[float, float] = (1.0, 1.0),
    latency_ms: Optional[float] = None,
) -> Tuple[np.ndarray, int, int]:
    """Dibuja cajas CT/T nítidas y un HUD translúcido arriba a la derecha (sin tapar radar ni mira)."""
    canvas = frame_bgr.copy()
    H, W = canvas.shape[:2]
    sx, sy = scale_xy
    boxes = result.boxes
    n_ct, n_t = 0, 0

    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        # Ordenar de menor a mayor confianza para que, ante solapamientos parciales, la mayor quede al frente
        order = np.argsort(confs)
        xyxy, confs, clss = xyxy[order], confs[order], clss[order]

        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
            x1i, y1i = int(round(x1 * sx)), int(round(y1 * sy))
            x2i, y2i = int(round(x2 * sx)), int(round(y2 * sy))
            col = CLASS_COLORS_BGR.get(cls_id, (0, 200, 0))
            name = CLASS_LABELS.get(cls_id, str(cls_id))
            if cls_id == 0:
                n_ct += 1
            elif cls_id == 1:
                n_t += 1

            # Contorno blanco fino exterior + caja de color del bando para máximo contraste
            cv2.rectangle(canvas, (x1i - 1, y1i - 1), (x2i + 1, y2i + 1), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x1i, y1i), (x2i, y2i), col, 2, cv2.LINE_AA)

            tag = f"{name} {conf * 100:.0f}%"
            font_scale = 0.56 if W >= 1000 else 0.48
            thick = 2 if W >= 1000 else 1
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            y_top = max(y1i - th - 8, 0)
            cv2.rectangle(canvas, (x1i, y_top), (x1i + tw + 10, y_top + th + 6), col, -1)
            cv2.putText(
                canvas, tag, (x1i + 5, y_top + th + 1),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA,
            )

    if latency_ms is not None and latency_ms > 0:
        fps_det = 1000.0 / latency_ms
        hud_txt = f"YOLOv11s+Escala/FOV | {latency_ms:4.1f}ms ({fps_det:4.0f} FPS) | CT:{n_ct} T:{n_t}"
        f_hud = 0.44 if W >= 1000 else 0.38
        (tw, th), _ = cv2.getTextSize(hud_txt, cv2.FONT_HERSHEY_SIMPLEX, f_hud, 1)
        pad_x, pad_y = 10, 7
        bx2 = W - 10
        bx1 = bx2 - tw - 2 * pad_x
        by1 = 8
        by2 = by1 + th + 2 * pad_y

        overlay = canvas.copy()
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by1 + 3), (119, 158, 27), -1)
        cv2.putText(
            canvas, hud_txt, (bx1 + pad_x, by1 + th + pad_y - 1),
            cv2.FONT_HERSHEY_SIMPLEX, f_hud, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return canvas, n_ct, n_t


def transcode_to_h264_silent(raw_mp4: Path, final_mp4: Path) -> bool:
    """Recodifica a H.264 (`yuv420p`, sin pista de audio) para compatibilidad universal."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None

    if not ffmpeg_bin:
        try:
            os.replace(str(raw_mp4), str(final_mp4))
        except PermissionError:
            alt = final_mp4.with_name(f"{final_mp4.stem}_new.mp4")
            os.replace(str(raw_mp4), str(alt))
            print(f"[AVISO] '{final_mp4.name}' está abierto en un reproductor; se guardó en '{alt.name}'.")
        return False

    cmd = [
        ffmpeg_bin, "-y",
        "-i", str(raw_mp4),
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(final_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw_mp4.unlink(missing_ok=True)
    return True


def run_on_video(
    model: YOLO,
    video_path: Path,
    out_dir: Path,
    conf: float,
    iou: float,
    imgsz: int,
    device,
    max_seconds: Optional[float],
    crop_vertical: bool = True,
) -> Path:
    """Procesa un video cuadro a cuadro, mide latencia de red+NMS y exporta MP4 H.264."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(fps_in * max_seconds) if max_seconds else total_frames

    crop_rows = detect_letterbox_crop_16x9(cap, w_in, h_in, total_frames) if crop_vertical else None
    if crop_rows is not None:
        cy0, cy1 = crop_rows
        w_src, h_src = w_in, cy1 - cy0
        w_out, h_out = (1280, 720) if w_src < 1280 else (w_src, h_src)
        print(f"[AUTO-CROP 16:9] Detectadas barras verticales ({w_in}x{h_in}) -> recorte activo filas {cy0}:{cy1} ({w_src}x{h_src}) escalado a {w_out}x{h_out}")
    else:
        cy0, cy1 = 0, h_in
        w_src, h_src = w_in, h_in
        w_out, h_out = w_in, h_in

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_dir / f"{video_path.stem}_raw_mp4v.mp4"
    final_mp4 = out_dir / f"{video_path.stem}_yolo11s_demo.mp4"

    # 1. Precargar recortes activos para medir inferencia continua en estado P0 de la GPU
    #    sin que la codificación de video en CPU fuerce estados ociosos (WDDM idle) entre cuadros.
    rois = []
    while True:
        ok, full_frame = cap.read()
        if not ok or (max_frames > 0 and len(rois) >= max_frames):
            break
        rois.append(full_frame[cy0:cy1, :].copy())
    cap.release()

    model.fuse()
    dummy = rois[0] if rois else np.zeros((h_src, w_src, 3), dtype=np.uint8)
    for _ in range(40):
        _ = model.predict(dummy, imgsz=imgsz, conf=conf, iou=iou, agnostic_nms=True, device=device, verbose=False)

    # Latencia pura de red en GPU (CUDA Graph + Event) + mediana de pre/post sobre el clip
    from src.evaluator import measure_pure_inference_ms
    pure_inf_ms, _ = measure_pure_inference_ms(Path(model.ckpt_path), imgsz=imgsz, device=device)

    print(f"[VIDEO] Ejecutando inferencia sobre '{video_path.name}' ({len(rois)} cuadros @ {fps_in:.1f} FPS, conf={conf:.2f}, agnostic_nms=True)...")
    preds = []
    for roi in rois:
        res = model.predict(roi, imgsz=imgsz, conf=conf, iou=iou, agnostic_nms=True, device=device, verbose=False)[0]
        sp = res.speed
        step_ms = float(sp.get("preprocess", 0.0) + pure_inf_ms + sp.get("postprocess", 0.0))
        preds.append((res, step_ms))

    # 2. Renderizado visual en HD y escritura de video
    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w_out, h_out))
    lat_ema = None
    frames_with_det = 0
    total_ct_boxes, total_t_boxes = 0, 0
    sx, sy = w_out / float(w_src), h_out / float(h_src)

    for idx, (roi, (res, step_ms)) in enumerate(zip(rois, preds), start=1):
        lat_ema = step_ms if lat_ema is None else (0.90 * lat_ema + 0.10 * step_ms)
        disp_frame = cv2.resize(roi, (w_out, h_out), interpolation=cv2.INTER_LANCZOS4) if (w_out != w_src or h_out != h_src) else roi
        vis, n_ct, n_t = draw_detections(disp_frame, res, scale_xy=(sx, sy), latency_ms=lat_ema)
        if (n_ct + n_t) > 0:
            frames_with_det += 1
            total_ct_boxes += n_ct
            total_t_boxes += n_t
        writer.write(vis)
    idx = len(rois)
    writer.release()
    print(f"  -> Latencia media pipeline en clip: {lat_ema:.2f} ms ({1000.0 / lat_ema:.1f} FPS)")

    h264_ok = transcode_to_h264_silent(tmp_mp4, final_mp4)
    codec_str = "H.264 (sin audio)" if h264_ok else "mp4v"
    print(f"[OK] Video exportado ({codec_str}): {final_mp4}")
    print(f"[STATS] Cuadros: {idx} | Con detecciones: {frames_with_det} ({frames_with_det / max(idx,1) * 100:.1f}%) | Cajas CT: {total_ct_boxes} | Cajas T: {total_t_boxes}")
    return final_mp4


def run_on_images(model: YOLO, img_paths: list[Path], out_dir: Path, conf: float, iou: float, imgsz: int, device, save_grid: bool = True) -> None:
    """Ejecuta inferencia sobre una lista de imágenes y opcionalmente exporta grilla 2x3 (Figura 8)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered_rgb = []

    for p in img_paths:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        res = model.predict(frame, imgsz=imgsz, conf=conf, iou=iou, agnostic_nms=True, device=device, verbose=False)[0]
        vis, _, _ = draw_detections(frame, res, scale_xy=(1.0, 1.0), latency_ms=None)
        cv2.imwrite(str(out_dir / f"pred_{p.name}"), vis)
        rendered_rgb.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

    if save_grid and len(rendered_rgb) >= 6:
        fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.75), dpi=300)
        panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
        for idx, ax in enumerate(axes.flat):
            ax.imshow(rendered_rgb[idx])
            ax.set_title(panel_tags[idx], fontsize=8.5, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout(pad=0.5)
        grid_png = out_dir / "fig9_inferencia_cualitativa_test.png"
        fig.savefig(grid_png, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"[OK] Mosaico cualitativo 2x3 guardado en: {grid_png}")

    print(f"[OK] {len(rendered_rgb)} imágenes anotadas guardadas en: {out_dir}")


def main() -> None:
    cfg = load_config()["project"]
    parser = argparse.ArgumentParser(description="Inferencia visual en imágenes o video (.mp4) con el modelo ganador.")
    parser.add_argument("--source", type=str, default=None, help="Imagen, carpeta o video .mp4. Si se omite, usa 6 muestras de Test.")
    parser.add_argument("--weights", type=str, default=str(WINNER_WEIGHTS_DEFAULT), help="Ruta al peso .pt.")
    parser.add_argument("--conf", type=float, default=cfg["conf_operativo"], help="Umbral de confianza (default: 0.49).")
    parser.add_argument("--iou", type=float, default=cfg["iou_nms"], help="Umbral IoU de NMS (default: 0.70).")
    parser.add_argument("--max-seconds", type=float, default=120.0, help="Duración máxima en segundos para videos (default: 120s).")
    parser.add_argument("--no-crop-vertical", action="store_true", help="Desactiva el recorte automático 16:9 en videos verticales.")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo ('auto', '0', 'cpu').")
    parser.add_argument("--out-dir", type=str, default=str(OUTPUTS_DIR / "demo"), help="Carpeta de salida.")
    args = parser.parse_args()

    weights_path = Path(args.weights).resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de pesos: {weights_path}")

    device = get_device(args.device)
    model = YOLO(str(weights_path))
    out_dir = Path(args.out_dir).resolve()

    if args.source is None:
        ds_dir, _ = download_dataset_if_needed()
        test_imgs = sorted(p for p in (ds_dir / "test" / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
        step = max(len(test_imgs) // 6, 1)
        sample_imgs = [test_imgs[i * step] for i in range(min(6, len(test_imgs)))]
        run_on_images(model, sample_imgs, out_dir, args.conf, args.iou, cfg["imgsz"], device, save_grid=True)
        return

    src_path = Path(args.source).resolve()
    if src_path.is_file() and src_path.suffix.lower() in VIDEO_EXTS:
        run_on_video(model, src_path, out_dir, args.conf, args.iou, cfg["imgsz"], device, args.max_seconds, crop_vertical=not args.no_crop_vertical)
    elif src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        run_on_images(model, [src_path], out_dir, args.conf, args.iou, cfg["imgsz"], device, save_grid=False)
    elif src_path.is_dir():
        imgs = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        run_on_images(model, imgs, out_dir, args.conf, args.iou, cfg["imgsz"], device, save_grid=(len(imgs) >= 6))
    else:
        raise ValueError(f"Formato o ruta no soportada en --source: {src_path}")


if __name__ == "__main__":
    main()
