<p align="center">
  <img src="va_app/static/logo_banner.svg" alt="SteelDefectVA: Human-in-the-Loop Visual Analytics for Steel Surface Inspection" width="720" />
</p>

# SteelDefectVA: Interactive Visual Analytics for Steel Surface Defect Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/YOLO-v26n%20%7C%20Ultralytics%208.4-0d9488.svg)](https://docs.ultralytics.com/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)

**SteelDefectVA** is a portable, closed-loop Visual Analytics workspace for inspecting, debugging, calibrating, and fine-tuning YOLO-based steel surface defect detectors on the **NEU-DET** dataset (1,800 grayscale hot-rolled steel images across 6 defect classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, and `scratches`).

Rather than stopping at static metrics or applying blind rule-based label scripts, SteelDefectVA links five interactive views directly to model computation, per-class Non-Maximum Suppression (NMS), bounding-box editing, incremental fine-tuning, and a live metallic-surface Out-of-Distribution (OOD) upload gate.

![SteelDefectVA 5-View Interactive Workspace](paper/figures/fig5_ui_workspace.png)

---

## End-to-End Methodology & Analytical Taxonomy

<p align="center">
  <img src="paper/figures/fig_pipeline_flow.svg" alt="SteelDefectVA End-to-End Methodology and Closed-Loop Flowchart" width="900" />
</p>

<details>
<summary><strong>View Analytical Framework Taxonomy (Failure Modes, Views, Interactions, Feedback &amp; Evaluation)</strong></summary>
<p align="center">
  <img src="paper/figures/fig_taxonomy.svg" alt="SteelDefectVA Analytical Framework Taxonomy" width="900" />
</p>
</details>

---

## Key Features

1. **Feature Embedding Map (View 1)**: 2D UMAP projection of cropped detection features colored by defect class and shaped by error type (`TP`, `LocConflict`, `Bkg FP`, `Misclassified`), with interactive lasso brushing to isolate visually confused defect clusters.
2. **Interactive Confusion & Error Matrix (View 2)**: Clickable `7x7` confusion matrix and stacked TIDE error breakdown bars that cross-filter the image inspection queue.
3. **HTML5 Canvas Image & Box Editor (View 3)**: Priority-ranked error queue paired with an interactive canvas where experts can drag box corners with live IoU updates, accept predictions as ground truth, merge fragmented crack boxes, relabel classes, compare against the blind 10px rule overlay, flag hard model errors, and view similar true-positive reference crops.
4. **Live Per-Class Threshold Calibration (View 4)**: Six pairs of Confidence and NMS IoU sliders that re-run class-aware OpenCV NMS across all 354 validation images in under 65 ms, updating KPIs, the confusion matrix, and per-class confidence histograms live.
5. **Run History, Feedback Retraining & Delta View (View 5)**: Tracks dataset and model provenance across runs, plots before-and-after Delta bars (`mAP@0.5`, `Recall`, `F1`, weak-class recall, and `FNR`), and lets you launch either **Quick Demo (2 epochs, CPU-friendly)** or **Full Fine-Tune (10 epochs, GPU)** directly from the browser.
6. **Live Steel Inspection & Non-Steel OOD Gate**: Upload any `.jpg` or `.png` photo to compare Baseline vs. VA-Improved predictions side by side. Non-steel images (color photos, charts, screenshots, documents) are automatically flagged and rejected before inference.
7. **VACP-Compatible State & Action API**: Exposes active workspace state and executable operations at `/api/vacp/state` and `/api/vacp/action`.

---

## Leak-Free Experimental Results (NEU-DET Validation Split, 354 Images)

All edits and hard-example oversampling were restricted strictly to the 1,416 training images, and every condition was evaluated on the exact same untouched 354-image raw validation set (836 unique ground-truth boxes):

| Condition | mAP@0.5 | mAP@50:95 | Precision | Recall | F1 | Missed Rate (FNR) | `crazing` Recall | `rolled-in` Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline A** (Raw Auto, Global 0.25) | 70.09% | 38.92% | 68.58% | 64.40% | 66.42% | 35.60% | 5.19% | 45.97% |
| **Baseline B** (Blind 10px Script, Global 0.25) | 67.56% | 38.55% | 65.77% | 64.04% | 64.89% | 35.96% | 4.44% | 43.55% |
| **VA Stage 1** (Threshold Calibration Only, 53 ms) | 70.09% | 38.92% | 58.16% | 73.24% | 64.83% | 26.76% | 48.15% | 62.90% |
| **VA Stage 2 Weights** (@ Same Global 0.25) | **73.43%** | **40.82%** | **70.87%** | 66.55% | **68.64%** | 33.45% | 13.33% | 45.16% |
| **VA Stage 2 (Full Closed-Loop VA)** | **73.43%** | **40.82%** | 58.68% | **78.38%** | 67.11% | **21.62%** | **54.81%** | **68.55%** |

---

## Quick Start (Works on Both GPU PCs and CPU-Only Laptops)

All pre-trained models, cached predictions, UMAP coordinates, and NEU-DET images are stored using relative paths so the repository runs out of the box after cloning.

### Windows (One-Click Setup)
```bash
git clone https://github.com/Qamar2001/SteelDefectVA.git
cd SteelDefectVA
```
1. Double-click **`setup_laptop.bat`** once to create a local virtual environment and install dependencies (`PyTorch`, `Ultralytics 8.4.107`, `FastAPI`, `Uvicorn`, `OpenCV`, `UMAP`).
2. Double-click **`start_va_app.bat`** to start the local server and open **http://localhost:8000** in your browser.

### Manual Command Line (Windows / Linux / macOS)
```bash
python -m venv venv_local
# Windows: venv_local\Scripts\activate  |  Linux/Mac: source venv_local/bin/activate
pip install -r va_app/requirements_portable.txt
python va_app/server.py
```
Then open **http://localhost:8000**.

### Reproducing the Full 4-Condition Experiments & IEEE Paper
```bash
# 1. Re-run all 4 experimental conditions (GPU recommended, ~14 min on GTX 1660 Ti)
python run_all_experiments.py

# 2. Regenerate all 300-DPI paper figures
python paper/generate_paper_figures.py

# 3. Compile the IEEE research paper (requires LaTeX / MiKTeX)
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Repository Layout

```text
├── va_app/
│   ├── server.py                  # FastAPI backend (NMS, box edits, retraining, OOD gate, VACP API)
│   ├── requirements_portable.txt  # Portable CPU/GPU dependencies
│   ├── static/                    # Modern dark-glass frontend (index.html, app.js, styles.css)
│   ├── splits/                    # Portable train_stems.txt (1,416) & val_stems.txt (354)
│   └── runs_store/                # Pre-trained weights, cached raw preds, UMAP & metrics for all 4 runs
├── NEU-DET/                       # Grayscale 200x200 steel images + raw & rule-cleaned YOLO labels
├── paper/
│   ├── main.tex                   # IEEE two-column LaTeX paper
│   ├── references.bib             # 22 verified BibTeX references
│   ├── main.pdf                   # Compiled 8-page IEEE research paper
│   └── figures/                   # 300-DPI figures and live workspace screenshots
├── experiments/
│   └── experiment_summary.json    # Complete 4-condition ablation metrics
├── run_all_experiments.py         # End-to-end leak-free training & evaluation runner
├── setup_laptop.bat               # One-click portable setup for CPU laptops
├── start_va_app.bat               # One-click launcher opening http://localhost:8000
└── LICENSE                        # MIT License
```

---

## Author & Contact

**Qamar Mehmood**  
Email: `qamarmehmood2001@gmail.com`
