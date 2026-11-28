#!/usr/bin/env python3
"""Generate Fig 6 directly from the live running FastAPI /api/predict_upload endpoint."""
import base64
from pathlib import Path
import cv2
import httpx
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_DIR / "paper" / "figures"
BASE_URL = "http://127.0.0.1:8000"


def b64_to_rgb(s):
    raw = base64.b64decode(s.split(",")[1])
    arr = np.frombuffer(raw, np.uint8)
    return cv2.cvtColor(cv2.imdecode(arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main():
    steel_bytes = (PROJECT_DIR / "NEU-DET" / "images" / "crazing_105.jpg").read_bytes()
    u_steel = httpx.post(
        f"{BASE_URL}/api/predict_upload",
        files={"file": ("crazing_105.jpg", steel_bytes, "image/jpeg")},
        data={"va_run_id": "run_3_va_closed_loop", "baseline_run_id": "run_0_baseline_raw"},
        timeout=30,
    ).json()

    nonsteel_bytes = (FIG_DIR / "fig2_ablation_perclass.png").read_bytes()
    u_ood = httpx.post(
        f"{BASE_URL}/api/predict_upload",
        files={"file": ("chart.png", nonsteel_bytes, "image/png")},
        data={"va_run_id": "run_3_va_closed_loop", "baseline_run_id": "run_0_baseline_raw"},
        timeout=30,
    ).json()

    img_base = b64_to_rgb(u_steel["baseline_image_b64"])
    img_va = b64_to_rgb(u_steel["va_image_b64"])
    img_ood = b64_to_rgb(u_ood["preview_b64"])

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.45), dpi=300, facecolor="white")
    plt.subplots_adjust(wspace=0.14, left=0.02, right=0.98, top=0.81, bottom=0.04)

    n_base = len(u_steel["baseline_detections"])
    n_va = len(u_steel["va_detections"])
    diag = u_ood["ood"]["diagnostics"]

    axes[0].imshow(img_base)
    axes[0].set_title(f"(a) Baseline A on crazing_105.jpg\n({n_base} box — misses crack network)", fontsize=8.8, fontweight="bold", color="#991b1b")
    axes[0].axis("off")

    axes[1].imshow(img_va)
    axes[1].set_title(f"(b) VA Stage 2 on crazing_105.jpg\n({n_va} boxes recovered, {u_steel['va_ms']} ms)", fontsize=8.8, fontweight="bold", color="#0f766e")
    axes[1].axis("off")

    axes[2].imshow(img_ood)
    axes[2].set_title(f"(c) Steel OOD Gate: Rejected Non-Steel\n(Sat={diag['mean_saturation']}, RGB Diff={diag['rgb_channel_diff']})", fontsize=8.5, fontweight="bold", color="#b45309")
    for sp in axes[2].spines.values():
        sp.set_edgecolor("#dc2626")
        sp.set_linewidth(2.2)
    axes[2].set_xticks([])
    axes[2].set_yticks([])

    fig.savefig(FIG_DIR / "fig6_live_upload_ood.png", dpi=300)
    plt.close(fig)
    print("✓ Saved fig6_live_upload_ood.png")


if __name__ == "__main__":
    main()
