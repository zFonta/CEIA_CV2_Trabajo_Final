# Detección y Clasificación de Jugadores en Counter-Strike en Tiempo Real Mediante Optimización Empírica de YOLOv11

**Trabajo Práctico Final — Visión por Computadora II (Edición 2026)**  
*Especialización en Inteligencia Artificial (CEIA) — Facultad de Ingeniería, Universidad de Buenos Aires (FIUBA)*

**Autores:**
- **Juan Sebastián Bonals** — `jsbonals@gmail.com`
- **Jose Andres Montes de Oca** — `amontesdeoca1982@gmail.com`
- **Federico Santiago Fontanari** — `federicofontanari@gmail.com`

---

## 1. Objetivo y Aplicación Práctica Real

Este directorio contiene la implementación modular y reproducible en Python del prototipo de detección y clasificación de jugadores **Counter-Terrorist (`CT`)** y **Terrorist (`T`)** en escenas de *Counter-Strike* mediante **Ultralytics YOLOv11**, diseñado para operar en tiempo real competitivo (**≥ 144 FPS**, latencia total `< 6.94 ms/cuadro` medida con `batch = 1`).

### Utilidad práctica en la industria de *e-sports*
- **Analítica táctica automatizada:** extracción no invasiva de posicionamiento, aperturas y mapas de calor desde video sin requerir telemetría interna del servidor.
- **Asistencia en retransmisiones (*broadcast*):** soporte para cámaras de observador inteligentes y superposición de indicadores en tiempo real.
- **Indexación automática de partidas:** localización rápida de duelos y jugadas clave en grabaciones extensas.

---

## 2. Justificación Técnica de las Tres Etapas Experimentales

Todo el flujo experimental se rige por condiciones fijas y reproducibles (`configs/experiments.yaml`: `seed = 42`, `imgsz = 640`, `AdamW`, hasta `200` épocas con `patience = 15`, `batch = 16` en entrenamiento y **`batch = 1` en prueba** para reflejar inferencia real cuadro a cuadro):

1. **Arquitectura base (`YOLOv11` libre de anclas):** se eligió un detector de una sola etapa frente a modelos de dos etapas (*Faster R-CNN*) por la exigencia estricta de `< 6.94 ms/cuadro`, aprovechando los bloques `C3k2`, `SPPF` y la atención espacial `C2PSA` para blancos pequeños.
2. **Etapa 1 — Selección de escala (`YOLOv11s`):** al evaluar `11n`, `11s`, `11m`, `11l` y `11x`, las variantes mayores saturan capacidad sobre las `2577` imágenes de entrenamiento y caen a `82.9–34.1 FPS`. Entre las dos únicas variantes `≥ 144 FPS`, **`YOLOv11s` (`161.9 FPS`, `6.18 ms`)** supera a `YOLOv11n` en **`+3.99 pp` de *Recall***, **`+2.35 pp` de `F1-Score`** y **`+1.58 pp` de `mAP@50-95`**.
3. **Etapa 2 — `Fine-Tuning (COCO)` vs. `Random Initialization`:** partir de pesos preentrenados en COCO reduce el tiempo de entrenamiento un **`51.9%`** (`68.2 → 32.8 min`, época óptima `95 → 67`) y mejora todas las métricas en prueba (`+4.13 pp` en *Recall*, `+2.57 pp` en `F1-Score` y `+1.88 pp` en `mAP@50-95`: `+2.82 pp` en `CT` y `+0.94 pp` en `T`) a idéntica velocidad de inferencia.
4. **Etapa 3 — Ablación de aumentación de datos en dominio FPS:**
   - **`Escala/FOV` (`scale=0.75`, `translate=0.20`)** es la única estrategia con ganancia integral: **`52.69% mAP@50-95` (`+0.66 pp`)**, **`95.81% mAP@50` (`+1.00 pp`)**, **`94.17% F1-Score` (`+1.08 pp`)** y **`+1.20 pp`** sobre la clase más difícil (`T`), operando a **`162.5 FPS` (`6.15 ms`)** sin sobrecosto en inferencia.
   - **`Geometría FPS` (`-2.08 pp`)** demuestra por qué rotar/cizallar jugadores en un FPS (donde la cámara nunca tiene *roll*) ensancha las cajas verticales alineadas a los ejes absorbiendo fondo y desestabilizando `val/box_loss`.
   - **`Combinado` (`-1.21 pp`)** confirma que las mejoras individuales no son aditivas debido a la sobre-regularización sobre el mosaico base.

### Resumen Cuantitativo de Hitos (`Test`, `batch = 1`, RTX 4070 FP32)

| Modelo / Estrategia | Precision (%) | Recall (%) | F1-Score (%) | mAP@50 (%) | mAP@50-95 (%) | CT (50-95) | T (50-95) | Lat. (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv11n` (Fine-Tuning) | 92.95 | 88.62 | 90.74 | 93.91 | 50.45 | 51.31 | 49.58 | **3.91** | **255.5** |
| `YOLOv11s` (Random Initialization) | 92.67 | 88.48 | 90.52 | 93.01 | 50.15 | 50.56 | 49.74 | 5.83 | 171.5 |
| `YOLOv11s` (Fine-Tuning, Baseline) | 93.57 | **92.61** | 93.09 | 94.81 | 52.03 | 53.38 | 50.68 | 6.18 | 161.9 |
| **`YOLOv11s + Escala/FOV` (Ganador)** | **95.92** | 92.49 | **94.17** | **95.81** | **52.69** | **53.51** | **51.88** | 6.15 | 162.5 |

> En el umbral operativo **`conf = 0.49`** (que maximiza `F1` en `[0, 1]` con `94.3%`), el modelo ganador acierta el **`92.3%`** tanto en `CT` (`227/246`, `0` confusiones con `T`) como en `T` (`215/233`, `4` confusiones con `CT`), con solo `13` falsos positivos de fondo en `368` imágenes de prueba.

---

## 3. Estructura de Archivos

```text
Factorizado/
├── README.md                          # Documentación técnica y guía de reproducibilidad
├── requirements.txt                   # Dependencias para entorno local y Google Colab
├── .env.example                       # Plantilla para ROBOFLOW_API_KEY
├── configs/
│   └── experiments.yaml               # Hiperparámetros centralizados de las 3 etapas
├── weights/
│   └── yolo11s_escala_fov_best.pt     # Peso entrenado del modelo ganador (~18.3 MB)
├── results/                           # Resultados de referencia precomputados
│   ├── benchmark_etapa1_etapa2.csv    # Métricas unificadas en Test de Etapas 1 y 2
│   ├── benchmark_etapa3_ablation.csv  # Métricas unificadas en Test de Etapa 3
│   ├── ganador_diagnostico.json       # Umbral óptimo conf=0.49 y matriz de confusión
│   └── history/                       # Curvas de entrenamiento época a época (.csv)
├── src/                               # Paquete modular de Python
│   ├── utils.py                       # Semillas determinísticas, hardware (CUDA/CPU) y rutas
│   ├── dataset.py                     # Descarga Roboflow, YAML portable multi-SO y EDA
│   ├── trainer.py                     # Entrenamiento controlado y respaldo de checkpoints
│   ├── evaluator.py                   # Benchmark en Test (batch=1) con CUDA Graph / Event
│   └── plots.py                       # Generación de las figuras científicas en formato IEEE
└── scripts/                           # Scripts ejecutables por línea de comandos (CLI)
    ├── 01_download_and_eda.py         # Descarga/verifica dataset + auditoría EDA + Figura 1
    ├── 02_train_stages_1_2.py         # Reproduce Etapa 1 (escalas) y Etapa 2 (inicialización)
    ├── 03_train_stage_3_ablation.py   # Reproduce Etapa 3 (ablación de aumentación FPS)
    ├── 04_evaluate_benchmark.py       # Evalúa en vivo el modelo ganador sobre Test (batch=1)
    ├── 05_generate_paper_figures.py   # Regenera todas las figuras del paper en outputs/figures/
    └── 06_demo_inference.py           # Inferencia visual sobre imágenes o video .mp4 con FPS
```

---

## 4. Conjunto de Datos (Dataset)

- **Fuente pública:** [Counter Strike Object Detection Dataset (`v1`) — Roboflow Universe](https://universe.roboflow.com/counter-strike-uovxc/counter-strike-h9y80) (Licencia CC BY 4.0).
- **Tamaño y balance:** `3681` capturas (`640×640`) y `4919` cajas anotadas (`51.6% CT` vs. `48.4% T`), divididas en `Train` (`2577`), `Validation` (`736`) y `Test` (`368`).

### Opciones de descarga
1. **Automática por script (recomendada):** copie `.env.example` como `.env` agregando su `ROBOFLOW_API_KEY` gratuita de Roboflow, o pásela directamente por parámetro (`--api-key SU_CLAVE`). El script `01_download_and_eda.py` descargará el dataset en `data/Counter-Strike-1/`.
2. **Manual desde navegador:** descargue la **versión 1 (`v1`)** en formato **YOLOv11** desde el enlace de Roboflow y descomprímala en `data/Counter-Strike-1/` (también se detecta automáticamente si ya existe en `../Counter-Strike-1/`).

> Al iniciar cualquier script, `src/dataset.py` escribe automáticamente un archivo `data_portable.yaml` con las rutas absolutas del sistema actual, evitando errores de rutas relativas entre Windows, Linux, macOS y Google Colab.

---

## 5. Instalación del Entorno

### A. En PC Local (Windows / Linux / macOS — Python ≥ 3.10)

```bash
git clone -b VpC2_2026 https://github.com/AndresMontesDeOca/vision_computadora_II.git
cd vision_computadora_II/Factorizado

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

> **Nota para GPU NVIDIA en PC local:** si su entorno aún no cuenta con PyTorch compilado con CUDA, instálelo primero desde [pytorch.org](https://pytorch.org/get-started/locally/) antes de ejecutar `pip install -r requirements.txt`. Si no hay GPU disponible, todos los scripts hacen *fallback* automático a `CPU`.

### B. En Google Colab

```bash
!git clone -b VpC2_2026 https://github.com/AndresMontesDeOca/vision_computadora_II.git
%cd vision_computadora_II/Factorizado
!pip install -q -r requirements.txt
```

---

## 6. Instrucciones de Ejecución

### A. Evaluación inmediata, figuras y demostración (usando el modelo preentrenado incluido)

No requiere reentrenar los modelos: emplea `weights/yolo11s_escala_fov_best.pt` y los registros en `results/`.

```bash
# 1. Regenerar todas las figuras del paper IEEE (.png a 300 DPI y .pdf vectorial) en outputs/figures/
python scripts/05_generate_paper_figures.py

# 2. Descargar/verificar el dataset, auditar etiquetas y generar Figura 1 (EDA)
python scripts/01_download_and_eda.py --api-key TU_ROBOFLOW_API_KEY

# 3. Evaluar en vivo el modelo ganador sobre las 368 imágenes de Test (batch=1, conf=0.49)
python scripts/04_evaluate_benchmark.py

# 4. Generar mosaico de predicciones en Test (outputs/demo/)
python scripts/06_demo_inference.py

# 5. Procesar un video .mp4 con cajas CT (azul) / T (rojo) y HUD de FPS en tiempo real
python scripts/06_demo_inference.py --source ruta/a/partida.mp4 --max-seconds 120
```

### B. Reproducción de los entrenamientos por etapa (desde cero)

```bash
# Etapa 1: entrenar las 5 escalas preentrenadas (o filtrar con --models yolo11n yolo11s)
python scripts/02_train_stages_1_2.py --stage 1

# Etapa 2: entrenar Fine-Tuning (COCO) vs. Random Initialization sobre YOLOv11s
python scripts/02_train_stages_1_2.py --stage 2

# Etapa 3: entrenar una aumentación puntual (ej. la ganadora) o las 7 variantes completas
python scripts/03_train_stage_3_ablation.py --strategies aug_escala
python scripts/03_train_stage_3_ablation.py
```

Todos los scripts aceptan `--help` para consultar parámetros adicionales (`--device`, `--epochs`, `--batch`, `--data-dir`, `--force`).
