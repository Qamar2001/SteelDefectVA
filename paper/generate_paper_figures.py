#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI figures for the IEEE two-column research paper
from real experimental data in experiments/experiment_summary.json.
"""

import json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

PROJECT_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = PROJECT_DIR / "experiments"
NEUDET_DIR = PROJECT_DIR / "NEU-DET"
FIG_DIR = PROJECT_DIR / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
SHORT_CLS = ["craz", "incl", "patc", "pitt", "roll", "scra"]


def make_architecture_figure():
    """Fig 1: Clean two-column IEEE architecture diagram of SteelDefectVA."""
    fig, ax = plt.subplots(figsize=(10.5, 4.3), dpi=300, facecolor="white")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, tc="white", bc="#e2e8f0", fs_t=8.5, fs_b=7.2):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                                       facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=fs_t, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 0.45, body, ha="center", va="top", fontsize=fs_b, color=bc, linespacing=1.28)

    # Top Automated Pipeline Band
    band_top = mpatches.FancyBboxPatch((0.15, 2.85), 10.2, 1.30, boxstyle="round,pad=0.05,rounding_size=0.12",
                                       facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=1.0, linestyle="--")
    ax.add_patch(band_top)
    ax.text(0.30, 3.98, "A. Automated SteelDefectYOLO Pipeline (Versioned State: D_k, M_k, Theta_k)",
            fontsize=8.5, fontweight="bold", color="#0f172a")

    draw_box(0.30, 2.98, 2.05, 0.85, "1. Versioned Data (D_k)", "NEU-DET (1,800 grayscale)\nEdited Labels + Hard Flags", "#1e293b", "#0f172a")
    draw_box(2.75, 2.98, 2.15, 0.85, "2. YOLO26n Detector (M_k)", "Backbone Crop Features +\nRaw Detection Tensor", "#1d4ed8", "#1e3a8a")
    draw_box(5.30, 2.98, 2.25, 0.85, "3. Class-Aware Post-Proc", "Per-Class Thresholds Theta_k\nOpenCV NMS (<50 ms)", "#1d4ed8", "#1e3a8a")
    draw_box(7.95, 2.98, 2.25, 0.85, "4. Live Steel OOD Gate", "Upload Gate (Sat/Texture)\nBaseline vs VA Side-by-Side", "#0f766e", "#115e59")

    for x1, x2 in [(2.40, 2.70), (4.95, 5.25), (7.60, 7.90)]:
        ax.annotate("", xy=(x2, 3.40), xytext=(x1, 3.40), arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.25", color="#334155", lw=1.8))

    # Bottom VA Loop Band
    band_bot = mpatches.FancyBboxPatch((0.15, 0.18), 10.2, 2.15, boxstyle="round,pad=0.05,rounding_size=0.12",
                                       facecolor="#f0fdfa", edgecolor="#0d9488", linewidth=1.5)
    ax.add_patch(band_bot)
    ax.text(0.30, 2.14, "B. Proposed Closed-Loop Visual Analytics Workspace (SteelDefectVA — 5 Coordinated Views + VACP State API)",
            fontsize=8.5, fontweight="bold", color="#0f766e")

    draw_box(0.30, 0.36, 1.85, 1.58, "V1. UMAP Embedding", "2D Crop Feature Map\nColor=Class, Shape=Error\nLasso Brush Filtering\n[SVS Pattern]", "#0f766e", "#134e4a")
    draw_box(2.32, 0.36, 1.85, 1.58, "V2. Confusion & TIDE", "7x7 Clickable Matrix\nLocConflict vs Bkg FP\nPriority-Ranked Queue\n[GraphPolaris Pattern]", "#0f766e", "#134e4a")
    draw_box(4.34, 0.36, 1.90, 1.58, "V3. Box & Label Editor", "HTML5 Canvas Inspector\nDrag/Merge/Relabel GT\nLive IoU + Nearest TPs\n[PoseForge + SVS]", "#b45309", "#78350f")
    draw_box(6.41, 0.36, 1.85, 1.58, "V4. Threshold Sliders", "6-Class Conf & NMS IoU\nLive Density Histograms\nInstant Re-Eval (<50ms)\n[PoseForge Pattern]", "#b45309", "#78350f")
    draw_box(8.43, 0.36, 1.77, 1.58, "V5. Provenance & Delta", "Run DAG + Feedback Log\nFine-Tune Trigger (GPU/CPU)\nBefore vs After Delta Bars\n[UrbanTrace + VACP]", "#0f766e", "#134e4a")

    # Forward arrow down from Post-Proc to VA Workspace
    ax.annotate("", xy=(3.25, 2.38), xytext=(3.82, 2.95),
                arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.28", color="#0d9488", lw=2.2))
    ax.text(2.10, 2.58, "Raw Detections + Crops", fontsize=7.3, fontweight="bold", color="#0f766e")

    # Fast Feedback Arrow (V4 -> Post-Proc)
    ax.annotate("", xy=(6.45, 2.95), xytext=(7.25, 2.38),
                arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.28", color="#d97706", lw=2.2))
    ax.text(6.95, 2.57, "Fast Loop (<50ms): Theta_{k+1}", fontsize=7.3, fontweight="bold", color="#b45309")

    # Retraining Feedback Arrow (V3/V5 -> Dataset D_{k+1})
    ax.annotate("", xy=(1.25, 2.95), xytext=(1.25, 2.38),
                arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.28", color="#dc2626", lw=2.2))
    ax.text(0.22, 2.57, "Retrain Loop:\nD_{k+1}, w_i", fontsize=7.2, fontweight="bold", color="#b91c1c")

    plt.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300)
    plt.close(fig)


def make_ablation_figure(summary):
    """Fig 2: Per-Class Recall & Overall Ablation Comparison across all 4 real conditions."""
    runs = summary["runs"]
    short_names = ["Baseline A\n(Raw Auto)", "Baseline B\n(Blind 10px)", "VA Stage 1\n(Thresholds)", "VA Stage 2\n(Full VA Loop)"]
    colors = ["#64748b", "#ef4444", "#f59e0b", "#0d9488"]

    fig = plt.figure(figsize=(10.5, 4.0), dpi=300, facecolor="white")
    gs = GridSpec(1, 2, width_ratios=[1.45, 1.0], wspace=0.26, left=0.06, right=0.98, top=0.86, bottom=0.18)

    # Panel A: Per-Class Recall across the 4 conditions
    ax1 = fig.add_subplot(gs[0])
    x = np.arange(len(CLASS_NAMES))
    w = 0.20
    for idx, (r, sname, col) in enumerate(zip(runs, short_names, colors)):
        vals = [r["per_class"][c]["recall"] * 100 for c in CLASS_NAMES]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=sname.replace("\n", " "), color=col)
        if idx in (0, 3):
            for bx, v in zip(bars, vals):
                ax1.text(bx.get_x() + bx.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.5, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_NAMES, fontsize=8, fontweight="bold", rotation=18, ha="right")
    ax1.set_ylabel("Per-Class Recall (%)", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) Per-Class Defect Recall Across Experimental Conditions", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.2, ncol=2, framealpha=0.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Overall Recall, F1, mAP@0.5, and FNR (lower is better)
    ax2 = fig.add_subplot(gs[1])
    metrics_keys = ["mAP@0.5", "Recall", "F1 Score", "FNR (↓)"]
    xm = np.arange(len(metrics_keys))
    for idx, (r, sname, col) in enumerate(zip(runs, short_names, colors)):
        ov = r["overall"]
        mvals = [ov["mAP50"] * 100, ov["recall"] * 100, ov["f1"] * 100, ov["FNR_percent"]]
        bars = ax2.bar(xm + (idx - 1.5) * w, mvals, width=w, color=col)
        if idx in (0, 3):
            for bx, v in zip(bars, mvals):
                ax2.text(bx.get_x() + bx.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=6.4, fontweight="bold", color=col)

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics_keys, fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("Percentage (%)", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, 96)
    ax2.set_title("(b) Overall Metrics & Missed-Defect Rate (FNR)", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "fig2_ablation_perclass.png", dpi=300)
    plt.close(fig)


def make_delta_cm_figure(summary):
    """Fig 3: Side-by-side Baseline A vs VA Stage 2 Confusion Matrix + Cell-by-Cell Delta Matrix."""
    r0 = summary["runs"][0]
    r3 = summary["runs"][3]
    cm0 = np.array(r0["confusion_matrix"])
    cm3 = np.array(r3["confusion_matrix"])
    cmd = cm3 - cm0
    lbls = SHORT_CLS + ["Miss"]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), dpi=300, facecolor="white")
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.84, bottom=0.18)

    # Panel 1: Baseline A
    axes[0].imshow(cm0, cmap="Blues", aspect="auto")
    for r in range(7):
        for c in range(7):
            v = cm0[r, c]
            if v > 0:
                axes[0].text(c, r, str(v), ha="center", va="center", fontsize=7.5, color="white" if v > 80 else "#0f172a", fontweight="bold" if r == c or r == 6 else "normal")
    axes[0].set_title("(a) Baseline A (Global 0.25)", fontsize=9.5, fontweight="bold")

    # Panel 2: VA Stage 2
    axes[1].imshow(cm3, cmap="Blues", aspect="auto")
    for r in range(7):
        for c in range(7):
            v = cm3[r, c]
            if v > 0:
                axes[1].text(c, r, str(v), ha="center", va="center", fontsize=7.5, color="white" if v > 80 else "#0f172a", fontweight="bold" if r == c or r == 6 else "normal")
    axes[1].set_title("(b) VA Stage 2 (Closed-Loop)", fontsize=9.5, fontweight="bold")

    # Panel 3: Delta Matrix (VA - Baseline)
    vmax = max(10, int(np.max(np.abs(cmd))))
    axes[2].imshow(cmd, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for r in range(7):
        for c in range(7):
            v = cmd[r, c]
            if v != 0:
                axes[2].text(c, r, f"{v:+d}", ha="center", va="center", fontsize=7.2, color="white" if abs(v) > vmax * 0.55 else "#0f172a", fontweight="bold")
    axes[2].set_title("(c) Delta Matrix (VA − Baseline)", fontsize=9.5, fontweight="bold")

    for ax in axes:
        ax.set_xticks(range(7))
        ax.set_xticklabels(lbls, fontsize=7.8, rotation=28, ha="right")
        ax.set_yticks(range(7))
        ax.set_yticklabels(lbls, fontsize=7.8)
        ax.set_xlabel("Ground Truth (Col 7 = FPs)", fontsize=7.8)
    axes[0].set_ylabel("Predicted (Row 7 = Missed GT)", fontsize=8)

    fig.savefig(FIG_DIR / "fig3_delta_cm.png", dpi=300)
    plt.close(fig)


def make_label_audit_figure():
    """Fig 4: Qualitative comparison of Raw XML vs Blind 10px Rule vs Compactness-Guarded VA Audit."""
    def read_boxes(path):
        out = []
        if path.exists():
            for ln in path.read_text(encoding="utf-8").splitlines():
                p = ln.strip().split()
                if len(p) >= 5:
                    cx, cy, bw, bh = map(float, p[1:5])
                    out.append([(cx - bw / 2) * 200, (cy - bh / 2) * 200, (cx + bw / 2) * 200, (cy + bh / 2) * 200])
        return out

    # Pick a training crazing image where VA compactness-guarded merge fixed true overlap without blind background bloat
    stem = "crazing_105"
    for p in sorted((NEUDET_DIR / "labels_va_v1").glob("crazing_*.txt")):
        r_b = read_boxes(NEUDET_DIR / "labels" / p.name)
        bl_b = read_boxes(NEUDET_DIR / "labels_clean" / p.name)
        va_b = read_boxes(p)
        if len(r_b) >= 3 and len(va_b) < len(r_b) and len(bl_b) < len(va_b):
            stem = p.stem
            break

    img = cv2.cvtColor(cv2.imread(str(NEUDET_DIR / "images" / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
    b_raw = read_boxes(NEUDET_DIR / "labels" / f"{stem}.txt")
    b_blind = read_boxes(NEUDET_DIR / "labels_clean" / f"{stem}.txt")
    b_va = read_boxes(NEUDET_DIR / "labels_va_v1" / f"{stem}.txt")

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.3), dpi=300, facecolor="white")
    plt.subplots_adjust(wspace=0.14, left=0.02, right=0.98, top=0.84, bottom=0.04)

    configs = [
        (b_raw, "#f59e0b", "-", f"(a) Raw Labels ({len(b_raw)} boxes)"),
        (b_blind, "#dc2626", "--", f"(b) Blind 10px Rule ({len(b_blind)} merged)"),
        (b_va, "#10b981", "-", f"(c) VA Selective Audit ({len(b_va)} boxes)"),
    ]
    for ax, (boxes, col, ls, title) in zip(axes, configs):
        ax.imshow(img)
        for x1, y1, x2, y2 in boxes:
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=col, linewidth=2.2, linestyle=ls))
        ax.set_title(title, fontsize=9.2, fontweight="bold", color="#0f172a", pad=6)
        ax.axis("off")

    fig.savefig(FIG_DIR / "fig4_label_audit.png", dpi=300)
    plt.close(fig)


def main():
    make_architecture_figure()
    exp_file = EXP_DIR / "experiment_summary.json"
    if exp_file.exists():
        summary = json.loads(exp_file.read_text(encoding="utf-8"))
        make_ablation_figure(summary)
        make_delta_cm_figure(summary)
        make_label_audit_figure()
        print("✓ Generated all publication-grade figures in", FIG_DIR)
    else:
        print("Saved fig1_architecture.png; waiting for experiment_summary.json for data figures.")


if __name__ == "__main__":
    main()
