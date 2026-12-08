#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paso 5 — Generación reproducible de todas las figuras científicas del paper IEEE.

Funciona inmediatamente a partir de los resultados tabulados en `results/`,
guardando los archivos `.png` (300 DPI) y `.pdf` vectoriales en `outputs/figures/`.

Uso:
    python scripts/05_generate_paper_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import resolve_dataset_dir
from src.plots import (
    plot_fig1_eda,
    plot_fig2_pareto_scales,
    plot_fig3_stage2_convergence,
    plot_fig4_stage2_test,
    plot_fig5_ablation_test,
    plot_fig6_ablation_curves,
    plot_fig7_winner_diagnosis,
)
from src.utils import OUTPUTS_DIR, RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenera las figuras del paper IEEE desde results/.")
    parser.add_argument("--data-dir", type=str, default=None, help="Ruta opcional al dataset para Figura 1 (EDA).")
    parser.add_argument("--out-dir", type=str, default=str(OUTPUTS_DIR / "figures"), help="Carpeta de salida.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    baseline_csv = RESULTS_DIR / "benchmark_etapa1_etapa2.csv"
    ablation_csv = RESULTS_DIR / "benchmark_etapa3_ablation.csv"
    diag_json = RESULTS_DIR / "ganador_diagnostico.json"
    history_dir = RESULTS_DIR / "history"

    print(f"[INFO] Generando figuras del paper en: {out_dir}")

    ds_dir = resolve_dataset_dir(args.data_dir)
    if (ds_dir / "data.yaml").is_file():
        plot_fig1_eda(ds_dir, out_dir)
    else:
        print("  [OMITIDA] fig0_eda_balance_clases (dataset aún no descargado; ejecute 01_download_and_eda.py)")

    if baseline_csv.is_file():
        plot_fig2_pareto_scales(baseline_csv, out_dir)
        plot_fig4_stage2_test(baseline_csv, out_dir)

    if history_dir.is_dir():
        plot_fig3_stage2_convergence(history_dir, out_dir)
        plot_fig6_ablation_curves(history_dir, out_dir)

    if ablation_csv.is_file():
        plot_fig5_ablation_test(ablation_csv, out_dir)

    if baseline_csv.is_file() and ablation_csv.is_file() and diag_json.is_file():
        plot_fig7_winner_diagnosis(baseline_csv, ablation_csv, diag_json, out_dir)

    print(f"[OK] Figuras exportadas correctamente en: {out_dir}")


if __name__ == "__main__":
    main()
