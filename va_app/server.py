#!/usr/bin/env python3
"""
Portable FastAPI Backend for the SteelDefectYOLO Visual Analytics Workspace.
Works seamlessly on both GPU PCs (NVIDIA CUDA) and CPU-only laptops using relative paths only.

Start with:
    python va_app/server.py
Then open http://localhost:8000 in your browser.
"""

import base64
import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
NEUDET_DIR = PROJECT_DIR / "NEU-DET"
REPO_DIR = PROJECT_DIR / "SteelDefectYOLO"
RUNS_STORE = APP_DIR / "runs_store"
EDITS_STORE = APP_DIR / "edits_store"
WORKING_LABELS_DIR = EDITS_STORE / "labels_working"
STATIC_DIR = APP_DIR / "static"

for _d in [RUNS_STORE, EDITS_STORE, WORKING_LABELS_DIR, STATIC_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

CLASS_COLORS_BGR = {
    "crazing": (22, 115, 249),       # Orange (#F97316)
    "inclusion": (247, 85, 168),     # Purple (#A855F7)
    "patches": (129, 185, 16),       # Emerald (#10B981)
    "pitted_surface": (212, 182, 6), # Cyan (#06B6D4)
    "rolled-in_scale": (68, 68, 239),# Red (#EF4444)
    "scratches": (246, 130, 59),     # Blue (#3B82F6)
}

GLOBAL_THRESHOLDS = {c: {"conf": 0.25, "iou": 0.60} for c in CLASS_NAMES}

app = FastAPI(title="SteelDefectVA — Interactive Visual Analytics for Steel Surface Inspection")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory caches for <50ms interactive performance
MODEL_CACHE: Dict[str, YOLO] = {}
RAW_PREDS_CACHE: Dict[str, Dict[str, Any]] = {}
VACP_STATE: Dict[str, Any] = {
    "active_run_id": None,
    "compare_run_id": "run_0_baseline_raw",
    "active_thresholds": GLOBAL_THRESHOLDS,
    "active_filter": {"class": None, "error_type": None, "brushed_stems": []},
    "selected_stem": None,
}
RETRAIN_STATE: Dict[str, Any] = {
    "running": False,
    "progress": 0,
    "stage": "idle",
    "message": "Ready",
    "new_run_id": None,
    "error": None,
}


# ---------------------------------------------------------------------------
# Utility Helpers (Portable, Relative Paths)
# ---------------------------------------------------------------------------
def get_val_stems() -> List[str]:
    portable = APP_DIR / "splits" / "val_stems.txt"
    if portable.exists():
        return [s.strip() for s in portable.read_text(encoding="utf-8").splitlines() if s.strip()]
    val_txt = REPO_DIR / "datasets" / "neudet_yolo_val.txt"
    if val_txt.exists():
        return [Path(p.strip()).stem for p in val_txt.read_text(encoding="utf-8").splitlines() if p.strip()]
    for p in RUNS_STORE.glob("*/raw_val_preds.json"):
        return sorted(list(json.loads(p.read_text(encoding="utf-8")).keys()))
    return []


def get_train_stems() -> List[str]:
    portable = APP_DIR / "splits" / "train_stems.txt"
    if portable.exists():
        return [s.strip() for s in portable.read_text(encoding="utf-8").splitlines() if s.strip()]
    tr_txt = REPO_DIR / "datasets" / "neudet_yolo_train.txt"
    if tr_txt.exists():
        return [Path(p.strip()).stem for p in tr_txt.read_text(encoding="utf-8").splitlines() if p.strip()]
    val_set = set(get_val_stems())
    return [p.stem for p in sorted((NEUDET_DIR / "images").glob("*.jpg")) if p.stem not in val_set]


def compute_iou(b1, b2) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return float(inter / union) if union > 0 else 0.0


def load_yolo_boxes(label_file: Path, w: int = 200, h: int = 200) -> List[Dict[str, Any]]:
    boxes = []
    if not label_file.exists():
        return boxes
    seen = set()
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = round(max(0.0, (cx - bw / 2.0) * w), 2)
        y1 = round(max(0.0, (cy - bh / 2.0) * h), 2)
        x2 = round(min(float(w), (cx + bw / 2.0) * w), 2)
        y2 = round(min(float(h), (cy + bh / 2.0) * h), 2)
        key = (cls_id, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))
        if key in seen or x2 <= x1 + 1 or y2 <= y1 + 1:
            continue
        seen.add(key)
        boxes.append({
            "cls_id": cls_id,
            "cls_name": CLASS_NAMES[cls_id],
            "box": [x1, y1, x2, y2],
        })
    return boxes


def save_yolo_boxes(label_file: Path, boxes: List[Dict[str, Any]], w: int = 200, h: int = 200):
    lines = []
    for b in boxes:
        cls_id = int(b["cls_id"]) if "cls_id" in b else CLASS_NAMES.index(b["cls_name"])
        x1, y1, x2, y2 = [float(v) for v in b["box"]]
        x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
        if x2 <= x1 + 1 or y2 <= y1 + 1:
            continue
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    label_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def get_gt_for_stem(stem: str) -> List[Dict[str, Any]]:
    edited = WORKING_LABELS_DIR / f"{stem}.txt"
    if edited.exists():
        return load_yolo_boxes(edited)
    return load_yolo_boxes(NEUDET_DIR / "labels" / f"{stem}.txt")


def load_feedback_log() -> Dict[str, Any]:
    fp = EDITS_STORE / "feedback_log.json"
    if fp.exists():
        return json.loads(fp.read_text(encoding="utf-8"))
    return {"edits": [], "hard_flagged": [], "edited_stems": []}


def save_feedback_log(data: Dict[str, Any]):
    (EDITS_STORE / "feedback_log.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def get_cached_raw_preds(run_id: str) -> Dict[str, Any]:
    if run_id not in RAW_PREDS_CACHE:
        p = RUNS_STORE / run_id / "raw_val_preds.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Raw predictions not found for run {run_id}")
        RAW_PREDS_CACHE[run_id] = json.loads(p.read_text(encoding="utf-8"))
    return RAW_PREDS_CACHE[run_id]


def get_loaded_model(run_id: str) -> YOLO:
    if run_id not in MODEL_CACHE:
        w_path = RUNS_STORE / run_id / "best.pt"
        if not w_path.exists():
            raise HTTPException(status_code=404, detail=f"Model weights not found for run {run_id}")
        MODEL_CACHE[run_id] = YOLO(str(w_path))
    return MODEL_CACHE[run_id]


def apply_class_aware_nms(raw_preds: List[Dict[str, Any]], thresholds: Dict[str, Dict[str, float]]):
    kept = []
    for cls_name in CLASS_NAMES:
        c_cfg = thresholds.get(cls_name, {"conf": 0.25, "iou": 0.60})
        c_th = float(c_cfg["conf"])
        iou_th = float(c_cfg["iou"])
        c_preds = [p for p in raw_preds if p["cls_name"] == cls_name and float(p["conf"]) >= c_th]
        if not c_preds:
            continue
        boxes_xywh = [[p["box"][0], p["box"][1], p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]] for p in c_preds]
        scores = [float(p["conf"]) for p in c_preds]
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores, score_threshold=c_th, nms_threshold=iou_th)
        if len(idxs) > 0:
            for idx in np.array(idxs).reshape(-1):
                kept.append(c_preds[int(idx)])
    kept.sort(key=lambda x: x["conf"], reverse=True)
    return kept


def evaluate_with_thresholds(run_id: str, thresholds: Dict[str, Dict[str, float]], use_working_edits: bool = False):
    t0 = time.perf_counter()
    raw_map = get_cached_raw_preds(run_id)
    val_stems = get_val_stems()
    cm = np.zeros((7, 7), dtype=int)
    cls_stats = {c: {"tp": 0, "fp": 0, "fn": 0, "loc_conflict": 0, "bkg_fp": 0, "miscls": 0, "gt_total": 0} for c in CLASS_NAMES}
    detections = []
    image_priority = {}

    for stem in val_stems:
        img_name = f"{stem}.jpg"
        gts = get_gt_for_stem(stem) if use_working_edits else load_yolo_boxes(NEUDET_DIR / "labels" / f"{stem}.txt")
        for g in gts:
            cls_stats[g["cls_name"]]["gt_total"] += 1

        preds = apply_class_aware_nms(raw_map.get(stem, []), thresholds)
        matched_gt = set()
        img_score = 0.0
        img_err_counts = {"missed": 0, "loc_conflict": 0, "false_positive": 0, "misclassified": 0, "correct": 0}

        for p in preds:
            best_iou, best_gi = 0.0, -1
            for gi, g in enumerate(gts):
                if gi in matched_gt:
                    continue
                iv = compute_iou(p["box"], g["box"])
                if iv > best_iou:
                    best_iou, best_gi = iv, gi

            if best_iou >= 0.50 and best_gi >= 0:
                matched_gt.add(best_gi)
                g = gts[best_gi]
                cm[p["cls_id"], g["cls_id"]] += 1
                if p["cls_id"] == g["cls_id"]:
                    cls_stats[p["cls_name"]]["tp"] += 1
                    err_type = "correct"
                else:
                    cls_stats[p["cls_name"]]["fp"] += 1
                    cls_stats[p["cls_name"]]["miscls"] += 1
                    cls_stats[g["cls_name"]]["fn"] += 1
                    err_type = "misclassified"
                    img_score += 1.5 * float(p["conf"])
                img_err_counts[err_type] += 1
                detections.append({
                    "image": img_name,
                    "stem": stem,
                    "predicted_class": p["cls_name"],
                    "confidence": round(float(p["conf"]), 4),
                    "pred_box": p["box"],
                    "matched_gt_class": g["cls_name"],
                    "matched_gt_box": g["box"],
                    "iou": round(float(best_iou), 4),
                    "error_type": err_type,
                })
            else:
                any_iou, any_g = 0.0, None
                for g in gts:
                    iv = compute_iou(p["box"], g["box"])
                    if iv > any_iou:
                        any_iou, any_g = iv, g
                cm[p["cls_id"], 6] += 1
                cls_stats[p["cls_name"]]["fp"] += 1
                if any_iou >= 0.10 and any_g is not None and any_g["cls_id"] == p["cls_id"]:
                    cls_stats[p["cls_name"]]["loc_conflict"] += 1
                    err_type = "loc_conflict"
                    img_score += (1.0 - any_iou) * float(p["conf"]) + 0.5
                else:
                    cls_stats[p["cls_name"]]["bkg_fp"] += 1
                    err_type = "false_positive"
                    img_score += float(p["conf"])
                img_err_counts[err_type] += 1
                detections.append({
                    "image": img_name,
                    "stem": stem,
                    "predicted_class": p["cls_name"],
                    "confidence": round(float(p["conf"]), 4),
                    "pred_box": p["box"],
                    "matched_gt_class": any_g["cls_name"] if (any_iou >= 0.10 and any_g) else "NONE",
                    "matched_gt_box": any_g["box"] if (any_iou >= 0.10 and any_g) else [],
                    "iou": round(float(any_iou), 4),
                    "error_type": err_type,
                })

        for gi, g in enumerate(gts):
            if gi not in matched_gt:
                cm[6, g["cls_id"]] += 1
                cls_stats[g["cls_name"]]["fn"] += 1
                img_err_counts["missed"] += 1
                img_score += 1.2 if g["cls_name"] in ("crazing", "rolled-in_scale") else 0.8
                detections.append({
                    "image": img_name,
                    "stem": stem,
                    "predicted_class": "NONE",
                    "confidence": 0.0,
                    "pred_box": [],
                    "matched_gt_class": g["cls_name"],
                    "matched_gt_box": g["box"],
                    "iou": 0.0,
                    "error_type": "missed",
                })

        primary_cls = gts[0]["cls_name"] if gts else stem.rsplit("_", 1)[0]
        image_priority[stem] = {
            "stem": stem,
            "image": img_name,
            "primary_class": primary_cls,
            "priority_score": round(img_score, 3),
            **img_err_counts,
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tot_tp = sum(s["tp"] for s in cls_stats.values())
    tot_fp = sum(s["fp"] for s in cls_stats.values())
    tot_fn = sum(s["fn"] for s in cls_stats.values())
    ov_p = tot_tp / max(1, tot_tp + tot_fp)
    ov_r = tot_tp / max(1, tot_tp + tot_fn)
    ov_f1 = 2 * ov_p * ov_r / max(1e-9, ov_p + ov_r)

    per_class = {}
    for c in CLASS_NAMES:
        s = cls_stats[c]
        cp = s["tp"] / max(1, s["tp"] + s["fp"])
        cr = s["tp"] / max(1, s["tp"] + s["fn"])
        cf1 = 2 * cp * cr / max(1e-9, cp + cr)
        per_class[c] = {
            "precision": round(cp, 4),
            "recall": round(cr, 4),
            "f1": round(cf1, 4),
            "FNR_percent": round((1.0 - cr) * 100.0, 2),
            "FDR_percent": round((1.0 - cp) * 100.0, 2),
            "tp": s["tp"],
            "fp": s["fp"],
            "fn": s["fn"],
            "loc_conflict": s["loc_conflict"],
            "bkg_fp": s["bkg_fp"],
            "miscls": s["miscls"],
            "gt_total": s["gt_total"],
        }

    # Build confidence distributions per class (from raw predictions down to 0.05) for View 4 histograms
    conf_hist = {}
    for c in CLASS_NAMES:
        tp_c = [d["confidence"] for d in detections if d["predicted_class"] == c and d["error_type"] == "correct"]
        fp_c = [d["confidence"] for d in detections if d["predicted_class"] == c and d["error_type"] in ("false_positive", "loc_conflict", "misclassified")]
        # Also include raw suppressed predictions below threshold so View 4 shows what lies below the slider!
        c_th = float(thresholds.get(c, {"conf": 0.25})["conf"])
        suppressed_c = []
        for stem in val_stems:
            for p in raw_map.get(stem, []):
                if p["cls_name"] == c and 0.05 <= float(p["conf"]) < c_th:
                    suppressed_c.append(round(float(p["conf"]), 4))
        conf_hist[c] = {"tp": tp_c, "fp": fp_c, "below_thresh": suppressed_c}

    priority_queue = sorted(image_priority.values(), key=lambda x: x["priority_score"], reverse=True)

    return {
        "eval_latency_ms": round(elapsed_ms, 2),
        "overall": {
            "precision": round(ov_p, 4),
            "recall": round(ov_r, 4),
            "f1": round(ov_f1, 4),
            "FNR_percent": round((1.0 - ov_r) * 100.0, 2),
            "FDR_percent": round((1.0 - ov_p) * 100.0, 2),
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "loc_conflict": sum(s["loc_conflict"] for s in cls_stats.values()),
            "bkg_fp": sum(s["bkg_fp"] for s in cls_stats.values()),
            "miscls": sum(s["miscls"] for s in cls_stats.values()),
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "detections": detections,
        "priority_queue": priority_queue,
        "conf_hist": conf_hist,
    }


# ---------------------------------------------------------------------------
# Steel Surface Domain Gate / Out-of-Distribution (OOD) Validator
# ---------------------------------------------------------------------------
def check_steel_surface_ood(img_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Validate whether an uploaded image is consistent with grayscale hot-rolled steel surface
    imagery (NEU-DET domain) vs. an out-of-distribution non-steel photo (e.g., portrait,
    outdoor color photo, UI screenshot, document scan, cartoon, or solid color).
    """
    h, w = img_bgr.shape[:2]
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    rgb_diff = float(np.mean((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0))

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    high_sat_frac = float(np.mean(hsv[:, :, 1] > 45))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_small = cv2.resize(gray, (200, 200)).astype(np.float32)
    mean_lum = float(np.mean(gray_small))
    std_lum = float(np.std(gray_small))
    extreme_frac = float(np.mean((gray_small > 246) | (gray_small < 6)))

    gx = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
    grad_mean = float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))

    # Check if edge density is overly sparse/binary (like text documents or line diagrams)
    lap_var = float(cv2.Laplacian(gray_small, cv2.CV_32F).var())
    aspect = max(w, h) / max(1.0, float(min(w, h)))

    reasons = []
    if rgb_diff > 14.0 or mean_sat > 22.0 or high_sat_frac > 0.12:
        reasons.append(f"color image detected (mean saturation={mean_sat:.1f}, RGB channel divergence={rgb_diff:.1f})")
    if extreme_frac > 0.35:
        reasons.append(f"large flat white/black background ({extreme_frac*100:.0f}% extreme pixels — looks like a document/screenshot)")
    if std_lum < 7.0:
        reasons.append(f"nearly uniform/blank image (intensity std={std_lum:.1f})")
    if std_lum > 88.0:
        reasons.append(f"excessive high-contrast dynamic range (std={std_lum:.1f}, atypical for steel strip texture)")
    if mean_lum > 225.0 or mean_lum < 20.0:
        reasons.append(f"atypical brightness (mean luminance={mean_lum:.1f})")
    if aspect > 2.6:
        reasons.append(f"extreme aspect ratio ({aspect:.1f}:1)")
    if grad_mean < 12.0:
        reasons.append(f"missing fine metallic surface texture (gradient mean={grad_mean:.1f})")

    is_steel = len(reasons) == 0
    if is_steel:
        msg = "Verified grayscale metallic surface texture compatible with NEU-DET steel inspection."
    else:
        msg = (
            "This image does not appear to be a hot-rolled steel surface photo ("
            + "; ".join(reasons)
            + "). Please upload a grayscale steel surface inspection image (e.g., from NEU-DET)."
        )

    return {
        "is_steel": is_steel,
        "message": msg,
        "diagnostics": {
            "resolution": f"{w}x{h}",
            "mean_saturation": round(mean_sat, 2),
            "rgb_channel_diff": round(rgb_diff, 2),
            "mean_luminance": round(mean_lum, 2),
            "intensity_std": round(std_lum, 2),
            "extreme_pixel_pct": round(extreme_frac * 100.0, 1),
            "texture_gradient": round(grad_mean, 2),
            "laplacian_var": round(lap_var, 1),
        },
    }


def draw_annotated_b64(img_bgr: np.ndarray, dets: List[Dict[str, Any]], title_banner: str) -> str:
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    # Upscale small 200x200 NEU-DET images to 400x400 for crisp label rendering
    scale = 2.0 if max(h, w) <= 260 else 1.0
    if scale != 1.0:
        vis = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)

    for d in dets:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in d["box"]]
        col = CLASS_COLORS_BGR.get(d["cls_name"], (0, 220, 100))
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        lbl = f"{d['cls_name']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 6, ty), col, -1)
        cv2.putText(vis, lbl, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", vis)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def serve_index():
    idx = STATIC_DIR / "index.html"
    if not idx.exists():
        return HTMLResponse("<h2>VA frontend static/index.html not yet built.</h2>")
    return HTMLResponse(idx.read_text(encoding="utf-8"))


@app.get("/api/image_file/{stem}")
def serve_neudet_image(stem: str):
    img_p = NEUDET_DIR / "images" / f"{stem}.jpg"
    if not img_p.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(str(img_p), media_type="image/jpeg")


@app.get("/api/runs")
def list_runs():
    idx_file = RUNS_STORE / "index.json"
    if idx_file.exists():
        order = json.loads(idx_file.read_text(encoding="utf-8")).get("run_order", [])
    else:
        order = sorted([d.name for d in RUNS_STORE.iterdir() if d.is_dir() and (d / "meta.json").exists()])

    runs = []
    for rid in order:
        mp = RUNS_STORE / rid / "meta.json"
        if mp.exists():
            runs.append(json.loads(mp.read_text(encoding="utf-8")))

    fb = load_feedback_log()
    return {
        "hardware": {
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (Portable Mode)",
        },
        "classes": CLASS_NAMES,
        "runs": runs,
        "feedback_summary": {
            "total_edits": len(fb.get("edits", [])),
            "edited_stems_count": len(fb.get("edited_stems", [])),
            "edited_stems": fb.get("edited_stems", []),
            "hard_flagged_count": len(fb.get("hard_flagged", [])),
            "recent_edits": fb.get("edits", [])[-15:][::-1],
        },
        "retrain_state": RETRAIN_STATE,
    }


@app.get("/api/run/{run_id}")
def get_run_detail(run_id: str):
    mp = RUNS_STORE / run_id / "meta.json"
    if not mp.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    umap_p = RUNS_STORE / run_id / "umap.json"
    umap_rows = json.loads(umap_p.read_text(encoding="utf-8")) if umap_p.exists() else []

    eval_live = evaluate_with_thresholds(run_id, meta["thresholds"])
    # Preserve official PR-curve mAP50 from meta
    eval_live["overall"]["mAP50"] = meta["overall"].get("mAP50", 0.0)
    eval_live["overall"]["mAP50_95"] = meta["overall"].get("mAP50_95", 0.0)
    for c in CLASS_NAMES:
        eval_live["per_class"][c]["mAP50"] = meta["per_class"].get(c, {}).get("mAP50", 0.0)
        eval_live["per_class"][c]["mAP50_95"] = meta["per_class"].get(c, {}).get("mAP50_95", 0.0)

    VACP_STATE["active_run_id"] = run_id
    VACP_STATE["active_thresholds"] = meta["thresholds"]

    return {
        "meta": meta,
        "umap": umap_rows,
        "eval": eval_live,
    }


class ThresholdReq(BaseModel):
    run_id: str
    thresholds: Dict[str, Dict[str, float]]
    use_working_edits: bool = False


@app.post("/api/recompute_thresholds")
def recompute_thresholds(req: ThresholdReq):
    mp = RUNS_STORE / req.run_id / "meta.json"
    if not mp.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    out = evaluate_with_thresholds(req.run_id, req.thresholds, use_working_edits=req.use_working_edits)
    out["overall"]["mAP50"] = meta["overall"].get("mAP50", 0.0)
    out["overall"]["mAP50_95"] = meta["overall"].get("mAP50_95", 0.0)
    for c in CLASS_NAMES:
        out["per_class"][c]["mAP50"] = meta["per_class"].get(c, {}).get("mAP50", 0.0)
    VACP_STATE["active_thresholds"] = req.thresholds
    return out


class SaveThresholdsReq(BaseModel):
    run_id: str
    thresholds: Dict[str, Dict[str, float]]


@app.post("/api/save_thresholds")
def save_thresholds(req: SaveThresholdsReq):
    out_p = EDITS_STORE / "thresholds_active.json"
    out_p.write_text(json.dumps({"run_id": req.run_id, "thresholds": req.thresholds, "saved_at": datetime.now().isoformat()}, indent=2), encoding="utf-8")
    fb = load_feedback_log()
    fb["edits"].append({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "op": "save_thresholds",
        "stem": "ALL_CLASSES",
        "detail": ", ".join([f"{c[:4]}={req.thresholds[c]['conf']:.2f}" for c in CLASS_NAMES]),
    })
    save_feedback_log(fb)
    return {"status": "saved", "path": str(out_p.relative_to(PROJECT_DIR))}


@app.get("/api/image_detail/{run_id}/{stem}")
def get_image_detail(run_id: str, stem: str, thresholds_json: Optional[str] = None):
    img_p = NEUDET_DIR / "images" / f"{stem}.jpg"
    if not img_p.exists():
        raise HTTPException(status_code=404, detail=f"Image {stem} not found")

    meta = json.loads((RUNS_STORE / run_id / "meta.json").read_text(encoding="utf-8"))
    thresholds = json.loads(thresholds_json) if thresholds_json else meta["thresholds"]

    gt_boxes = get_gt_for_stem(stem)
    raw_gt_boxes = load_yolo_boxes(NEUDET_DIR / "labels" / f"{stem}.txt")
    rule_clean_boxes = load_yolo_boxes(NEUDET_DIR / "labels_clean" / f"{stem}.txt")

    raw_map = get_cached_raw_preds(run_id)
    preds = apply_class_aware_nms(raw_map.get(stem, []), thresholds)

    # Match predictions to current GT boxes for live IoU display
    matched = set()
    pred_details = []
    for p in preds:
        best_iou, best_gi = 0.0, -1
        for gi, g in enumerate(gt_boxes):
            if gi in matched:
                continue
            iv = compute_iou(p["box"], g["box"])
            if iv > best_iou:
                best_iou, best_gi = iv, gi
        if best_iou >= 0.50 and best_gi >= 0:
            matched.add(best_gi)
            err_t = "correct" if p["cls_id"] == gt_boxes[best_gi]["cls_id"] else "misclassified"
        else:
            any_i = max([compute_iou(p["box"], g["box"]) for g in gt_boxes if g["cls_id"] == p["cls_id"]] + [0.0])
            best_iou = any_i if any_i > best_iou else best_iou
            err_t = "loc_conflict" if any_i >= 0.10 else "false_positive"
        pred_details.append({**p, "iou": round(best_iou, 4), "error_type": err_t})

    # Find top-4 nearest true-positive neighbor crops in UMAP space (SVS supporting evidence!)
    umap_p = RUNS_STORE / run_id / "umap.json"
    neighbors = []
    if umap_p.exists():
        urows = json.loads(umap_p.read_text(encoding="utf-8"))
        cur_pts = [r for r in urows if r["stem"] == stem]
        if cur_pts:
            cx, cy = cur_pts[0]["x"], cur_pts[0]["y"]
            tp_pts = [r for r in urows if r["stem"] != stem and r["error_type"] == "correct"]
            tp_pts.sort(key=lambda r: (r["x"] - cx) ** 2 + (r["y"] - cy) ** 2)
            seen_nb = set()
            for r in tp_pts:
                if r["stem"] not in seen_nb:
                    seen_nb.add(r["stem"])
                    neighbors.append({
                        "stem": r["stem"],
                        "predicted_class": r["predicted_class"],
                        "confidence": r["confidence"],
                        "iou": r["iou"],
                    })
                if len(neighbors) >= 4:
                    break

    fb = load_feedback_log()
    VACP_STATE["selected_stem"] = stem
    return {
        "stem": stem,
        "image_url": f"/api/image_file/{stem}",
        "gt_boxes": gt_boxes,
        "raw_gt_count": len(raw_gt_boxes),
        "rule_clean_boxes": rule_clean_boxes,
        "predictions": pred_details,
        "is_edited": (WORKING_LABELS_DIR / f"{stem}.txt").exists(),
        "is_hard_flagged": stem in fb.get("hard_flagged", []),
        "neighbors": neighbors,
    }


class BoxEditReq(BaseModel):
    stem: str
    gt_boxes: List[Dict[str, Any]]
    op: str = "edit_boxes"
    detail: str = ""
    hard_flagged: Optional[bool] = None


@app.post("/api/save_box_edits")
def save_box_edits(req: BoxEditReq):
    save_yolo_boxes(WORKING_LABELS_DIR / f"{req.stem}.txt", req.gt_boxes)
    fb = load_feedback_log()
    if req.stem not in fb["edited_stems"]:
        fb["edited_stems"].append(req.stem)
    if req.hard_flagged is not None:
        if req.hard_flagged and req.stem not in fb["hard_flagged"]:
            fb["hard_flagged"].append(req.stem)
        elif not req.hard_flagged and req.stem in fb["hard_flagged"]:
            fb["hard_flagged"].remove(req.stem)
    fb["edits"].append({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "op": req.op,
        "stem": req.stem,
        "detail": req.detail or f"{len(req.gt_boxes)} GT boxes saved",
    })
    save_feedback_log(fb)
    return {
        "status": "saved",
        "stem": req.stem,
        "gt_count": len(req.gt_boxes),
        "total_edits": len(fb["edits"]),
        "hard_flagged_count": len(fb["hard_flagged"]),
    }


@app.get("/api/delta/{base_run_id}/{target_run_id}")
def get_run_delta(base_run_id: str, target_run_id: str):
    bp = RUNS_STORE / base_run_id / "meta.json"
    tp = RUNS_STORE / target_run_id / "meta.json"
    if not bp.exists() or not tp.exists():
        raise HTTPException(status_code=404, detail="One or both runs not found")
    b = json.loads(bp.read_text(encoding="utf-8"))
    t = json.loads(tp.read_text(encoding="utf-8"))

    overall_delta = {
        "mAP50": round((t["overall"].get("mAP50", 0) - b["overall"].get("mAP50", 0)) * 100, 2),
        "precision": round((t["overall"].get("precision", 0) - b["overall"].get("precision", 0)) * 100, 2),
        "recall": round((t["overall"].get("recall", 0) - b["overall"].get("recall", 0)) * 100, 2),
        "f1": round((t["overall"].get("f1", 0) - b["overall"].get("f1", 0)) * 100, 2),
        "FNR_percent": round(t["overall"].get("FNR_percent", 0) - b["overall"].get("FNR_percent", 0), 2),
        "loc_conflict": int(t["overall"].get("loc_conflict", 0) - b["overall"].get("loc_conflict", 0)),
    }
    per_class_delta = {}
    for c in CLASS_NAMES:
        bc = b["per_class"][c]
        tc = t["per_class"][c]
        per_class_delta[c] = {
            "mAP50": round((tc.get("mAP50", 0) - bc.get("mAP50", 0)) * 100, 2),
            "precision": round((tc.get("precision", 0) - bc.get("precision", 0)) * 100, 2),
            "recall": round((tc.get("recall", 0) - bc.get("recall", 0)) * 100, 2),
            "f1": round((tc.get("f1", 0) - bc.get("f1", 0)) * 100, 2),
            "FNR_percent": round(tc.get("FNR_percent", 0) - bc.get("FNR_percent", 0), 2),
        }
    cm_delta = (np.array(t["confusion_matrix"]) - np.array(b["confusion_matrix"])).tolist()
    return {
        "base": b,
        "target": t,
        "overall_delta": overall_delta,
        "per_class_delta": per_class_delta,
        "cm_delta": cm_delta,
    }


# ---------------------------------------------------------------------------
# Live Fine-Tuning Trigger (View 5: Apply Feedback & Retrain)
# ---------------------------------------------------------------------------
class RetrainReq(BaseModel):
    base_run_id: str
    mode: str = "quick_demo"  # "quick_demo" (2 ep on compact subset, fast even on CPU) or "full" (10 ep GPU)
    thresholds: Optional[Dict[str, Dict[str, float]]] = None


def _retrain_worker(base_run_id: str, mode: str, thresholds: Dict[str, Dict[str, float]]):
    global RETRAIN_STATE
    try:
        RETRAIN_STATE.update({"running": True, "progress": 10, "stage": "preparing_dataset", "message": "Compiling versioned dataset from expert feedback...", "error": None, "new_run_id": None})
        ts = datetime.now().strftime("%H%M%S")
        new_run_id = f"run_user_va_{ts}"
        ds_dir = EDITS_STORE / f"ds_{new_run_id}"
        for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
            (ds_dir / sub).mkdir(parents=True, exist_ok=True)

        train_stems = get_train_stems()
        val_stems = get_val_stems()
        fb = load_feedback_log()
        hard_set = set(fb.get("hard_flagged", []))
        edited_set = set(fb.get("edited_stems", []))

        # In quick_demo mode, select a balanced 120-image subset prioritizing weak classes & user edits (fast on CPU!)
        if mode == "quick_demo":
            chosen = []
            for s in train_stems:
                if s in hard_set or s in edited_set:
                    chosen.append(s)
            # Fill up to ~120 images stratified across classes
            per_cls = {c: 0 for c in CLASS_NAMES}
            for s in train_stems:
                c = s.rsplit("_", 1)[0]
                if c in per_cls and per_cls[c] < 20 and s not in chosen:
                    chosen.append(s)
                    per_cls[c] += 1
            active_train = chosen
            epochs = 2
        else:
            active_train = list(train_stems) + [s for s in train_stems if s in hard_set or s in edited_set]
            epochs = 10

        train_paths = []
        for s in active_train:
            src_img = NEUDET_DIR / "images" / f"{s}.jpg"
            dst_img = ds_dir / "images" / "train" / f"{s}.jpg"
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
            src_lbl = WORKING_LABELS_DIR / f"{s}.txt" if (WORKING_LABELS_DIR / f"{s}.txt").exists() else (NEUDET_DIR / "labels" / f"{s}.txt")
            shutil.copy2(src_lbl, ds_dir / "labels" / "train" / f"{s}.txt")
            train_paths.append(str(dst_img.resolve()))

        val_paths = []
        for s in val_stems:
            src_img = NEUDET_DIR / "images" / f"{s}.jpg"
            dst_img = ds_dir / "images" / "val" / f"{s}.jpg"
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
            shutil.copy2(NEUDET_DIR / "labels" / f"{s}.txt", ds_dir / "labels" / "val" / f"{s}.txt")
            val_paths.append(str(dst_img.resolve()))

        (ds_dir / "train.txt").write_text("\n".join(train_paths) + "\n", encoding="utf-8")
        (ds_dir / "val.txt").write_text("\n".join(val_paths) + "\n", encoding="utf-8")
        yaml_p = ds_dir / "data.yaml"
        yaml_p.write_text(
            f"path: {ds_dir.as_posix()}\ntrain: train.txt\nval: val.txt\nnc: 6\nnames:\n"
            + "\n".join([f"  {i}: {c}" for i, c in enumerate(CLASS_NAMES)]) + "\n",
            encoding="utf-8",
        )

        RETRAIN_STATE.update({"progress": 30, "stage": "training", "message": f"Fine-tuning YOLO26n ({epochs} epochs, {len(active_train)} train images)..."})
        base_weights = RUNS_STORE / base_run_id / "best.pt"
        t0 = time.perf_counter()
        model = YOLO(str(base_weights))
        res = model.train(
            data=str(yaml_p),
            epochs=epochs,
            imgsz=320,
            batch=16 if torch.cuda.is_available() else 8,
            workers=0 if not torch.cuda.is_available() else 2,
            optimizer="AdamW",
            lr0=0.0004,
            close_mosaic=0,
            project=str(EDITS_STORE / "retrain_runs"),
            name=new_run_id,
            exist_ok=True,
            verbose=False,
        )
        t_sec = time.perf_counter() - t0
        best_pt = Path(res.save_dir) / "weights" / "best.pt"

        RETRAIN_STATE.update({"progress": 75, "stage": "evaluating", "message": "Evaluating fine-tuned model & updating Delta view..."})
        run_dir = RUNS_STORE / new_run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        portable_pt = run_dir / "best.pt"
        shutil.copy2(best_pt, portable_pt)

        # Extract raw predictions for View 4 sliders
        eval_model = YOLO(str(portable_pt))
        cached_raw = {}
        for stem in val_stems:
            pr = eval_model.predict(str(NEUDET_DIR / "images" / f"{stem}.jpg"), imgsz=320, conf=0.03, iou=0.85, end2end=False, verbose=False)[0]
            plist = []
            if pr.boxes is not None and len(pr.boxes) > 0:
                for b, c, k in zip(pr.boxes.xyxy.cpu().numpy(), pr.boxes.conf.cpu().numpy(), pr.boxes.cls.cpu().numpy().astype(int)):
                    plist.append({"cls_id": int(k), "cls_name": CLASS_NAMES[int(k)], "conf": round(float(c), 4), "box": [round(float(x), 2) for x in b]})
            cached_raw[stem] = plist
        (run_dir / "raw_val_preds.json").write_text(json.dumps(cached_raw), encoding="utf-8")
        RAW_PREDS_CACHE[new_run_id] = cached_raw

        eval_out = evaluate_with_thresholds(new_run_id, thresholds)
        val_ap = eval_model.val(data=str(yaml_p), split="val", imgsz=320, batch=16, conf=0.001, iou=0.60, end2end=False, plots=False, verbose=False)
        eval_out["overall"]["mAP50"] = round(float(val_ap.box.map50), 4)
        eval_out["overall"]["mAP50_95"] = round(float(val_ap.box.map), 4)
        for idx, cid in enumerate(val_ap.box.ap_class_index):
            cname = CLASS_NAMES[int(cid)]
            _, _, ap50, ap = val_ap.box.class_result(idx)
            eval_out["per_class"][cname]["mAP50"] = round(float(ap50), 4)
            eval_out["per_class"][cname]["mAP50_95"] = round(float(ap), 4)

        # Reuse parent's UMAP layout coordinates structure or recompute fast
        parent_umap = RUNS_STORE / base_run_id / "umap.json"
        if parent_umap.exists():
            shutil.copy2(parent_umap, run_dir / "umap.json")

        meta = {
            "run_id": new_run_id,
            "label": f"Live VA Fine-Tune ({mode}, {ts})",
            "description": f"User-triggered {mode} fine-tune ({epochs} ep) from {base_run_id} with {len(edited_set)} edited & {len(hard_set)} flagged images.",
            "parent_id": base_run_id,
            "created_at": datetime.now().isoformat(),
            "train_time_sec": round(t_sec, 1),
            "eval_latency_ms": eval_out["eval_latency_ms"],
            "weights_rel": f"va_app/runs_store/{new_run_id}/best.pt",
            "thresholds": thresholds,
            "overall": eval_out["overall"],
            "per_class": eval_out["per_class"],
            "confusion_matrix": eval_out["confusion_matrix"],
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (run_dir / "detections.json").write_text(json.dumps(eval_out["detections"]), encoding="utf-8")

        idx_file = RUNS_STORE / "index.json"
        idx_data = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else {"run_order": []}
        if new_run_id not in idx_data["run_order"]:
            idx_data["run_order"].append(new_run_id)
        idx_file.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")

        RETRAIN_STATE.update({"running": False, "progress": 100, "stage": "done", "message": f"Completed in {t_sec:.1f}s! New run: {new_run_id}", "new_run_id": new_run_id})
    except Exception as e:
        RETRAIN_STATE.update({"running": False, "progress": 0, "stage": "error", "message": f"Retraining failed: {e}", "error": str(e)})


@app.post("/api/retrain")
def trigger_retrain(req: RetrainReq):
    if RETRAIN_STATE["running"]:
        return {"status": "already_running", "state": RETRAIN_STATE}
    meta = json.loads((RUNS_STORE / req.base_run_id / "meta.json").read_text(encoding="utf-8"))
    th = req.thresholds or meta["thresholds"]
    t = threading.Thread(target=_retrain_worker, args=(req.base_run_id, req.mode, th), daemon=True)
    t.start()
    return {"status": "started", "mode": req.mode}


@app.get("/api/retrain/status")
def get_retrain_status():
    return RETRAIN_STATE


# ---------------------------------------------------------------------------
# Live Steel Image Upload + OOD Domain Check + Baseline vs VA Inference
# ---------------------------------------------------------------------------
@app.post("/api/predict_upload")
async def predict_upload(
    file: UploadFile = File(...),
    va_run_id: str = Form("run_3_va_closed_loop"),
    baseline_run_id: str = Form("run_0_baseline_raw"),
    thresholds_json: Optional[str] = Form(None),
    override_ood: bool = Form(False),
):
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded file as a valid image.")

    ood = check_steel_surface_ood(img_bgr)
    if not ood["is_steel"] and not override_ood:
        # Return original preview + clear warning without running bogus detections
        ok, buf = cv2.imencode(".png", cv2.resize(img_bgr, (min(420, img_bgr.shape[1]), min(420, img_bgr.shape[0]))))
        preview_b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        return {
            "accepted": False,
            "ood": ood,
            "preview_b64": preview_b64,
        }

    # Resolve valid run IDs gracefully
    if not (RUNS_STORE / va_run_id / "best.pt").exists():
        avail = [d.name for d in sorted(RUNS_STORE.iterdir()) if (d / "best.pt").exists()]
        if not avail:
            raise HTTPException(status_code=404, detail="No trained models found in runs_store/")
        va_run_id = avail[-1]
    if not (RUNS_STORE / baseline_run_id / "best.pt").exists():
        baseline_run_id = va_run_id

    va_meta = json.loads((RUNS_STORE / va_run_id / "meta.json").read_text(encoding="utf-8"))
    va_thresholds = json.loads(thresholds_json) if thresholds_json else va_meta["thresholds"]

    # Run Baseline inference (fixed global 0.25 / 0.60)
    t0 = time.perf_counter()
    m_base = get_loaded_model(baseline_run_id)
    res_b = m_base.predict(img_bgr, imgsz=320, conf=0.03, iou=0.85, end2end=False, verbose=False)[0]
    raw_b = []
    if res_b.boxes is not None and len(res_b.boxes) > 0:
        for b, c, k in zip(res_b.boxes.xyxy.cpu().numpy(), res_b.boxes.conf.cpu().numpy(), res_b.boxes.cls.cpu().numpy().astype(int)):
            raw_b.append({"cls_id": int(k), "cls_name": CLASS_NAMES[int(k)], "conf": round(float(c), 4), "box": [round(float(x), 2) for x in b]})
    dets_base = apply_class_aware_nms(raw_b, GLOBAL_THRESHOLDS)
    base_ms = (time.perf_counter() - t0) * 1000.0

    # Run VA Model inference (with active per-class thresholds from View 4)
    t1 = time.perf_counter()
    m_va = get_loaded_model(va_run_id)
    res_v = m_va.predict(img_bgr, imgsz=320, conf=0.03, iou=0.85, end2end=False, verbose=False)[0]
    raw_v = []
    if res_v.boxes is not None and len(res_v.boxes) > 0:
        for b, c, k in zip(res_v.boxes.xyxy.cpu().numpy(), res_v.boxes.conf.cpu().numpy(), res_v.boxes.cls.cpu().numpy().astype(int)):
            raw_v.append({"cls_id": int(k), "cls_name": CLASS_NAMES[int(k)], "conf": round(float(c), 4), "box": [round(float(x), 2) for x in b]})
    dets_va = apply_class_aware_nms(raw_v, va_thresholds)
    va_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "accepted": True,
        "ood": ood,
        "baseline_run_id": baseline_run_id,
        "va_run_id": va_run_id,
        "baseline_ms": round(base_ms, 1),
        "va_ms": round(va_ms, 1),
        "baseline_detections": dets_base,
        "va_detections": dets_va,
        "baseline_image_b64": draw_annotated_b64(img_bgr, dets_base, "Baseline"),
        "va_image_b64": draw_annotated_b64(img_bgr, dets_va, "VA Model"),
    }


# ---------------------------------------------------------------------------
# VACP-Compatible State & Action Schema (Paper E Pattern)
# ---------------------------------------------------------------------------
@app.get("/api/vacp/state")
def vacp_get_state():
    return {
        "protocol": "VACP-v1-compatible",
        "workspace_state": VACP_STATE,
        "available_actions": [
            {"name": "set_thresholds", "params": {"run_id": "str", "thresholds": "dict[class -> {conf, iou}]"}},
            {"name": "get_priority_queue", "params": {"run_id": "str", "top_k": "int"}},
            {"name": "flag_hard_example", "params": {"stem": "str", "hard_flagged": "bool"}},
            {"name": "compare_runs", "params": {"base_run_id": "str", "target_run_id": "str"}},
        ],
    }


class VACPActionReq(BaseModel):
    action: str
    params: Dict[str, Any] = {}


@app.post("/api/vacp/action")
def vacp_execute_action(req: VACPActionReq):
    if req.action == "get_priority_queue":
        rid = req.params.get("run_id") or VACP_STATE["active_run_id"]
        top_k = int(req.params.get("top_k", 10))
        out = evaluate_with_thresholds(rid, VACP_STATE["active_thresholds"])
        return {"action": req.action, "items": out["priority_queue"][:top_k]}
    if req.action == "set_thresholds":
        rid = req.params.get("run_id") or VACP_STATE["active_run_id"]
        th = req.params["thresholds"]
        VACP_STATE["active_thresholds"] = th
        return {"action": req.action, "result": evaluate_with_thresholds(rid, th)["overall"]}
    if req.action == "compare_runs":
        return get_run_delta(req.params["base_run_id"], req.params["target_run_id"])
    raise HTTPException(status_code=400, detail=f"Unknown VACP action: {req.action}")


if __name__ == "__main__":
    import uvicorn

    print("=" * 70)
    print("SteelDefectVA — Interactive Visual Analytics Workspace")
    print("Open in browser: http://localhost:8000")
    print("=" * 70)
    uvicorn.run(app, host="127.0.0.1", port=8000)
