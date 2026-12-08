# -*- coding: utf-8 -*-
"""Generación de todas las figuras científicas del paper IEEE (métricas en % y pp)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def apply_ieee_style() -> None:
    """Configura tipografía serif y grosores estándar para columnas IEEE."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.45,
        "lines.linewidth": 1.4,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [FIG] {stem}.png / .pdf")


def plot_fig1_eda(dataset_dir: Path, out_dir: Path) -> None:
    """Figura 1: Balance de instancias anotadas CT vs. T en Train, Validation y Test."""
    apply_ieee_style()
    val_name = "valid" if (dataset_dir / "valid" / "labels").is_dir() else "val"
    splits = {
        "Train": dataset_dir / "train" / "labels",
        "Validation": dataset_dir / val_name / "labels",
        "Test": dataset_dir / "test" / "labels",
    }
    counts_by_split = {}
    for label, lbl_dir in splits.items():
        c = {0: 0, 1: 0}
        if lbl_dir.is_dir():
            for txt_p in lbl_dir.glob("*.txt"):
                for ln in txt_p.read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if parts and int(parts[0]) in c:
                        c[int(parts[0])] += 1
        counts_by_split[label] = c

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    x = np.arange(len(splits))
    w = 0.35
    ct_vals = [counts_by_split[k][0] for k in splits]
    t_vals = [counts_by_split[k][1] for k in splits]

    b1 = ax.bar(x - w / 2, ct_vals, width=w, label="Counter-Terrorist (CT)", color="#1f5a99", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x + w / 2, t_vals, width=w, label="Terrorist (T)", color="#c0392b", edgecolor="black", linewidth=0.6)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 35, f"{int(h)}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(list(splits.keys()))
    ax.set_ylabel("Instancias anotadas (cantidad)")
    ax.set_ylim(0, max(ct_vals + t_vals + [1]) * 1.18)
    ax.grid(axis="y", linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="lightgray", loc="upper right")
    plt.tight_layout()
    _save_fig(fig, out_dir, "fig0_eda_balance_clases")


def plot_fig2_pareto_scales(baseline_csv: Path, out_dir: Path) -> None:
    """Figura 2: Frontera precisión-velocidad y latencia (batch=1) de las 5 escalas."""
    apply_ieee_style()
    df_all = pd.read_csv(baseline_csv)
    models_5 = ["YOLOv11n", "YOLOv11s", "YOLOv11m", "YOLOv11l", "YOLOv11x"]
    df_5 = df_all[df_all["Modelo"].isin(models_5)].copy()
    df_5["Modelo"] = pd.Categorical(df_5["Modelo"], categories=models_5, ordered=True)
    df_5 = df_5.sort_values("Modelo").reset_index(drop=True)
    df_5["mAP50_95_pct"] = df_5["mAP@50-95"] * 100.0

    colors = {"YOLOv11n": "#1b9e77", "YOLOv11s": "#7570b3", "YOLOv11m": "#e6ab02", "YOLOv11l": "#d95f02", "YOLOv11x": "#666666"}
    markers = {"YOLOv11n": "o", "YOLOv11s": "s", "YOLOv11m": "^", "YOLOv11l": "D", "YOLOv11x": "P"}
    offsets = {
        "YOLOv11x": (0, -22, "center"),
        "YOLOv11l": (6, 9, "left"),
        "YOLOv11m": (8, -18, "left"),
        "YOLOv11s": (6, 9, "left"),
        "YOLOv11n": (-8, -18, "right"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95))
    ax = axes[0]
    ax.axvline(60, color="#555555", linestyle="--", linewidth=0.9, label="Umbral mínimo (60 FPS)")
    ax.axvline(144, color="#7570b3", linestyle=":", linewidth=0.9, label="Estándar competitivo (144 FPS)")
    for _, row in df_5.iterrows():
        m = row["Modelo"]
        sz = 45 + row["Params (M)"] * 4.5
        edge = "black" if m in ("YOLOv11n", "YOLOv11s") else "#444444"
        lw = 1.4 if m in ("YOLOv11n", "YOLOv11s") else 0.7
        ax.scatter(row["FPS (Total Pipeline)"], row["mAP50_95_pct"], s=sz,
                   color=colors[m], marker=markers[m], edgecolors=edge, linewidth=lw, zorder=4)
        dx, dy, ha = offsets.get(m, (4, 8, "left"))
        ax.annotate(f"{m}\n({row['Params (M)']:.1f}M)",
                    (row["FPS (Total Pipeline)"], row["mAP50_95_pct"]),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.2, ha=ha, fontweight="bold" if m in ("YOLOv11n", "YOLOv11s") else "normal")

    ax.set_xlim(0, df_5["FPS (Total Pipeline)"].max() * 1.12)
    ax.set_ylim(df_5["mAP50_95_pct"].min() - 1.2, df_5["mAP50_95_pct"].max() + 1.4)
    ax.set_xlabel("Velocidad de pipeline completo (FPS)")
    ax.set_ylabel("mAP@50-95 en Test (%)")
    ax.set_title("(a) Compromiso precisión vs. velocidad", pad=4)
    ax.grid(True, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="lightgray", fontsize=6.8)

    ax2 = axes[1]
    x = np.arange(len(df_5))
    bars = ax2.bar(x, df_5["Latencia Total (ms)"], width=0.52,
                   color=[colors[m] for m in df_5["Modelo"]], edgecolor="black", linewidth=0.6, alpha=0.88)
    for bar, fps_v in zip(bars, df_5["FPS (Total Pipeline)"]):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f} ms\n({fps_v:.0f} FPS)",
                 ha="center", va="bottom", fontsize=6.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(df_5["Modelo"])
    ax2.set_ylabel("Latencia total por cuadro (ms)")
    ax2.set_ylim(0, df_5["Latencia Total (ms)"].max() * 1.24)
    ax2.set_title("(b) Latencia de inferencia (batch = 1)", pad=4)
    ax2.grid(axis="y", linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, out_dir, "fig2_pareto_5_modelos")


def plot_fig3_stage2_convergence(history_dir: Path, out_dir: Path) -> None:
    """Figura 3: Curvas de convergencia Fine-Tuning (COCO) vs. Random Initialization."""
    apply_ieee_style()
    series = [
        ("yolo11s_results.csv", "YOLOv11s — Fine-Tuning (COCO)", "#7570b3"),
        ("yolo11s_random_init_results.csv", "YOLOv11s — Random Initialization", "#b0abd8"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
    for fname, label, col in series:
        p = history_dir / fname
        if not p.is_file():
            continue
        df_c = pd.read_csv(p)
        df_c.columns = df_c.columns.str.strip()
        axes[0].plot(df_c["epoch"], df_c["metrics/mAP50-95(B)"] * 100.0, label=label, color=col, linewidth=2.0)
        axes[1].plot(df_c["epoch"], df_c["val/box_loss"], label=label, color=col, linewidth=2.0)

    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("mAP@50-95 en Validation (%)")
    axes[0].set_title("(a) Convergencia de mAP@50-95 (YOLOv11s)", pad=4)
    axes[0].grid(True, linestyle="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="lightgray", fontsize=7.2)

    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Pérdida de localización (val/box_loss)")
    axes[1].set_title("(b) Evolución de val/box_loss (YOLOv11s)", pad=4)
    axes[1].grid(True, linestyle="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(loc="upper right", frameon=True, facecolor="white", edgecolor="lightgray", fontsize=7.2)

    plt.tight_layout()
    _save_fig(fig, out_dir, "fig3_transfer_vs_scratch_curvas")


def plot_fig4_stage2_test(baseline_csv: Path, out_dir: Path) -> None:
    """Figura 4: Desempeño en Test de Fine-Tuning (COCO) frente a Random Initialization."""
    apply_ieee_style()
    df_all = pd.read_csv(baseline_csv)
    label_map = {
        "YOLOv11s": "YOLOv11s — Fine-Tuning (COCO)",
        "YOLOv11s (Random Initialization)": "YOLOv11s — Random Initialization",
        "YOLOv11s (Scratch)": "YOLOv11s — Random Initialization",
    }
    df_2 = df_all[df_all["Modelo"].isin(label_map.keys())].copy()
    df_2["Estrategia"] = df_2["Modelo"].map(label_map)
    order_disp = ["YOLOv11s — Fine-Tuning (COCO)", "YOLOv11s — Random Initialization"]
    df_2["Estrategia"] = pd.Categorical(df_2["Estrategia"], categories=order_disp, ordered=True)
    df_2 = df_2.sort_values("Estrategia").reset_index(drop=True)
    colors_2 = ["#7570b3", "#b0abd8"]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0))
    metrics_cls = ["Precision", "Recall", "F1-Score", "mAP@50"]
    x = np.arange(len(metrics_cls))
    w = 0.34
    for i, (_, row) in enumerate(df_2.iterrows()):
        vals = [row[m] * 100.0 for m in metrics_cls]
        bars = axes[0].bar(x + (i - 0.5) * w, vals, width=w, label=row["Estrategia"], color=colors_2[i], edgecolor="none")
        for bar, v in zip(bars, vals):
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=6.4, fontweight="bold" if i == 0 else "normal")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_cls)
    axes[0].set_ylabel("Puntuación en Test (%)")
    axes[0].set_ylim(84.0, 102.2)
    axes[0].set_title("(a) Métricas de detección en YOLOv11s", pad=4)
    axes[0].grid(axis="y", linestyle="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", edgecolor="lightgray", fontsize=6.8)

    metrics_loc = ["mAP@50-95", "mAP@50-95 (ct)", "mAP@50-95 (t)"]
    x2 = np.arange(len(metrics_loc))
    for i, (_, row) in enumerate(df_2.iterrows()):
        vals = [row[m] * 100.0 for m in metrics_loc]
        bars = axes[1].bar(x2 + (i - 0.5) * w, vals, width=w, label=row["Estrategia"], color=colors_2[i], edgecolor="none")
        for bar, v in zip(bars, vals):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.20, f"{v:.2f}%",
                         ha="center", va="bottom", fontsize=6.4, fontweight="bold" if i == 0 else "normal")

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Global", "Clase CT", "Clase T"])
    axes[1].set_ylabel("mAP@50-95 en Test (%)")
    axes[1].set_ylim(47.0, 56.8)
    axes[1].set_title("(b) mAP@50-95 global y por clase (YOLOv11s)", pad=4)
    axes[1].grid(axis="y", linestyle="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(loc="upper right", frameon=True, facecolor="white", edgecolor="lightgray", fontsize=6.8)

    plt.tight_layout()
    _save_fig(fig, out_dir, "fig4_transfer_vs_scratch_test")


def plot_fig5_ablation_test(ablation_csv: Path, out_dir: Path) -> None:
    """Figura 5: Impacto Δ mAP@50-95 y equilibrio CT vs. T en Etapa 3."""
    apply_ieee_style()
    df_plot = pd.read_csv(ablation_csv)
    short_map = {
        "YOLOv11s (Baseline)": "Baseline",
        "YOLOv11s + Escala/FOV": "Escala/FOV",
        "YOLOv11s + Geometría FPS": "Geometría",
        "YOLOv11s + CutMix (Oclusión)": "CutMix",
        "YOLOv11s + MixUp (Humo/Flash)": "MixUp",
        "YOLOv11s + Fotometría CS": "Fotometría",
        "YOLOv11s + CloseMosaic(20)": "CloseMosaic",
        "YOLOv11s + Combinado": "Combinado",
    }
    df_plot["Etiqueta"] = df_plot["Modelo"].map(lambda s: short_map.get(s, s.replace("YOLOv11s + ", "")))
    df_plot["delta_pp"] = df_plot["Δ mAP@50-95"] * 100.0
    df_plot["ct_pct"] = df_plot["mAP@50-95 (ct)"] * 100.0
    df_plot["t_pct"] = df_plot["mAP@50-95 (t)"] * 100.0

    df_delta = df_plot[df_plot["Etiqueta"] != "Baseline"].sort_values("delta_pp")
    colors = ["#1b9e77" if e == "Escala/FOV" else ("#d95f02" if e == "Geometría" else "#bdbdbd") for e in df_delta["Etiqueta"]]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95))
    bars = axes[0].barh(df_delta["Etiqueta"], df_delta["delta_pp"], color=colors, edgecolor="black", linewidth=0.6, alpha=0.9)
    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    axes[0].set_xlabel("Variación de mAP@50-95 respecto al baseline (pp)")
    axes[0].set_title("(a) Impacto de cada estrategia (Test)", pad=4)
    axes[0].grid(axis="x", linestyle="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    lim_x = max(abs(df_delta["delta_pp"].min()), abs(df_delta["delta_pp"].max())) * 1.48
    axes[0].set_xlim(-lim_x, lim_x)
    for bar, val in zip(bars, df_delta["delta_pp"]):
        dx = 0.08 if val >= 0 else -0.08
        ha = "left" if val >= 0 else "right"
        axes[0].text(val + dx, bar.get_y() + bar.get_height() / 2, f"{val:+.2f} pp", va="center", ha=ha, fontsize=6.9, fontweight="bold")

    x = np.arange(len(df_plot))
    w = 0.36
    axes[1].bar(x - w / 2, df_plot["ct_pct"], width=w, label="CT", color="#1f5a99", edgecolor="black", linewidth=0.5)
    axes[1].bar(x + w / 2, df_plot["t_pct"], width=w, label="T", color="#c0392b", edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_plot["Etiqueta"], rotation=32, ha="right", fontsize=7.2)
    axes[1].set_ylabel("mAP@50-95 por clase (%)")
    axes[1].set_ylim(45.0, max(df_plot["ct_pct"].max(), df_plot["t_pct"].max()) + 4.0)
    axes[1].set_title("(b) Equilibrio entre clases (CT vs. T)", pad=4)
    axes[1].grid(axis="y", linestyle="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(loc="upper right", ncol=2, fontsize=7.0, frameon=True, facecolor="white", edgecolor="lightgray")

    plt.tight_layout()
    _save_fig(fig, out_dir, "fig5_aug_ablation_delta_y_clases")


def plot_fig6_ablation_curves(history_dir: Path, out_dir: Path) -> None:
    """Figura 6: Evolución en Validation destacando Escala/FOV, Baseline y Geometría FPS."""
    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.85))

    bg_exps = ["aug_cutmix", "aug_mixup", "aug_fotometria", "aug_combinado"]
    bg_a, bg_b = None, None
    for exp_id in bg_exps:
        p = history_dir / f"{exp_id}_results.csv"
        if p.is_file():
            df_c = pd.read_csv(p)
            df_c.columns = df_c.columns.str.strip()
            lbl = "Otras estrategias (4)" if bg_a is None else None
            la, = axes[0].plot(df_c["epoch"], df_c["metrics/mAP50-95(B)"] * 100.0, color="#c4c4c4", linewidth=0.65, alpha=0.65, zorder=2, label=lbl)
            lb, = axes[1].plot(df_c["epoch"], df_c["val/box_loss"], color="#c4c4c4", linewidth=0.65, alpha=0.65, zorder=2, label=lbl)
            if bg_a is None:
                bg_a, bg_b = la, lb

    heroes = [
        ("yolo11s_results.csv", "Baseline (11s)", "#7570b3", 1.15, 3),
        ("aug_geometria_results.csv", "Geometría FPS", "#d95f02", 1.15, 4),
        ("aug_escala_results.csv", "Escala/FOV", "#1b9e77", 1.30, 5),
    ]
    ha_map, hb_map = {}, {}
    for fname, lbl, col, lw, z in heroes:
        p = history_dir / fname
        if p.is_file():
            df_c = pd.read_csv(p)
            df_c.columns = df_c.columns.str.strip()
            ha_map[lbl], = axes[0].plot(df_c["epoch"], df_c["metrics/mAP50-95(B)"] * 100.0, color=col, linewidth=lw, zorder=z, label=lbl)
            hb_map[lbl], = axes[1].plot(df_c["epoch"], df_c["val/box_loss"], color=col, linewidth=lw, zorder=z, label=lbl)

    order = ["Escala/FOV", "Baseline (11s)", "Geometría FPS"]
    handles_a = [ha_map[k] for k in order if k in ha_map] + ([bg_a] if bg_a is not None else [])
    labels_a = [k for k in order if k in ha_map] + (["Otras estrategias (4)"] if bg_a is not None else [])
    handles_b = [hb_map[k] for k in order if k in hb_map] + ([bg_b] if bg_b is not None else [])
    labels_b = [k for k in order if k in hb_map] + (["Otras estrategias (4)"] if bg_b is not None else [])

    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("mAP@50-95 en Validation (%)")
    axes[0].set_title("(a) Evolución de mAP@50-95", pad=4)
    axes[0].grid(True, linestyle="--")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(handles_a, labels_a, loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="lightgray")

    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Pérdida de localización (val/box_loss)")
    axes[1].set_title("(b) Evolución de val/box_loss", pad=4)
    axes[1].grid(True, linestyle="--")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(handles_b, labels_b, loc="upper right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="lightgray")

    plt.tight_layout()
    _save_fig(fig, out_dir, "fig6_aug_curvas_validacion")


def plot_fig7_winner_diagnosis(baseline_csv: Path, ablation_csv: Path, diag_json: Path, out_dir: Path) -> None:
    """Figura 7: Matriz de confusión normalizada en Greys + evolución de las etapas."""
    apply_ieee_style()
    diag = json.loads(diag_json.read_text(encoding="utf-8"))
    cm_raw = np.array(diag["confusion_matrix"], dtype=float)
    cm_norm = cm_raw / (cm_raw.sum(axis=0, keepdims=True) + 1e-9)
    etq = ["CT", "T", "Fondo"]

    df_u = pd.read_csv(baseline_csv)
    df_a = pd.read_csv(ablation_csv)
    best_aug_row = df_a[df_a["Modelo"] != "YOLOv11s (Baseline)"].sort_values("mAP@50-95", ascending=False).iloc[0]

    milestones = []
    for mod_candidates, label_h in [
        (["YOLOv11n"], "11n\nFine-Tuning"),
        (["YOLOv11s (Random Initialization)", "YOLOv11s (Scratch)"], "11s\nRandom Init."),
        (["YOLOv11s"], "11s\nFine-Tuning"),
    ]:
        sub = df_u[df_u["Modelo"].isin(mod_candidates)]
        if not sub.empty:
            r = sub.iloc[0]
            milestones.append((label_h, r["mAP@50-95"] * 100.0, r["FPS (Total Pipeline)"]))
    milestones.append(("11s +\nEscala/FOV", best_aug_row["mAP@50-95"] * 100.0, best_aug_row["FPS (Total Pipeline)"]))

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.95), gridspec_kw={"width_ratios": [1.0, 1.38]})
    axes[0].imshow(cm_norm, cmap="Greys", vmin=0.0, vmax=1.05)
    axes[0].set_xticks(range(3))
    axes[0].set_yticks(range(3))
    axes[0].set_xticklabels(etq)
    axes[0].set_yticklabels(etq)
    axes[0].set_xlabel("Clase real (Ground Truth)")
    axes[0].set_ylabel("Clase predicha")
    axes[0].set_title(f"(a) Matriz de confusión (conf = {diag.get('conf_opt', 0.49):.2f})", pad=6)
    for r in range(3):
        for c_idx in range(3):
            v_norm = cm_norm[r, c_idx]
            v_cnt = int(cm_raw[r, c_idx])
            txt_color = "white" if v_norm > 0.55 else "black"
            axes[0].text(c_idx, r, f"{v_norm * 100:.1f}%\n({v_cnt})", ha="center", va="center",
                         color=txt_color, fontsize=7.2, fontweight="bold" if r == c_idx else "normal")

    ax2 = axes[1]
    x = np.arange(len(milestones))
    maps_h = [m[1] for m in milestones]
    fps_h = [m[2] for m in milestones]
    cols_h = ["#bdbdbd", "#b0abd8", "#7570b3", "#1b9e77"]

    bars = ax2.bar(x, maps_h, width=0.52, color=cols_h[: len(milestones)], edgecolor="black", linewidth=0.65)
    for i, (bar, m_v, fps_v) in enumerate(zip(bars, maps_h, fps_h)):
        ax2.text(bar.get_x() + bar.get_width() / 2, m_v + 0.18, f"{m_v:.2f}%\n({fps_v:.0f} FPS)",
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold" if i == len(milestones) - 1 else "normal")

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in milestones], fontsize=7.6)
    ax2.set_ylabel("mAP@50-95 en Test (%)")
    ax2.set_ylim(min(maps_h) - 2.0, max(maps_h) + 2.0)
    ax2.set_title("(b) Evolución del pipeline (Test)", pad=6)
    ax2.grid(axis="y", linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    _save_fig(fig, out_dir, "fig7_ganador_confusion_y_pr")
