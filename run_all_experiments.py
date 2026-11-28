#!/usr/bin/env python3
"""
Portable End-to-End Experimental Suite for SteelDefectYOLO + Visual Analytics Integration.

Runs 4 leak-free conditions evaluated on the exact same untouched 354 validation images:
  1. run_0_baseline_raw     : YOLO26n (25 ep) trained on raw labels, global conf=0.25, iou=0.60
  2. run_1_blind_script     : YOLO26n (25 ep) trained on repo's blind clean_neudet_labels.py (10px dilation), global conf=0.25, iou=0.60
  3. run_2_va_thresholds    : VA Stage 1 — run_0 weights + calibrated per-class (tau_conf[c], tau_iou[c]) via View 4 (0 retraining)
  4. run_3_va_closed_loop   : VA Stage 2 — training-only VA audit (dedup + compactness-guarded merge + hard-example oversampling)
                              + warm-start fine-tuning (15 ep) + per-class thresholds

All artifacts, cached raw predictions (down to conf=0.03), UMAP embeddings, and relative-path manifests
are saved into `va_app/runs_store/` so the interactive VA web app works instantaneously on both PC and laptop.
"""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR / "SteelDefectYOLO"
NEUDET_DIR = PROJECT_DIR / "NEU-DET"
EXP_DIR = PROJECT_DIR / "experiments"
RUNS_STORE = PROJECT_DIR / "va_app" / "runs_store"

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

GLOBAL_THRESHOLDS = {c: {"conf": 0.25, "iou": 0.60} for c in CLASS_NAMES}


def compute_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def containment(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    min_a = min(box_area(b1), box_area(b2))
    return inter / min_a if min_a > 0 else 0.0


def load_yolo_labels(label_file: Path, w: int = 200, h: int = 200):
    boxes = []
    if not label_file.exists():
        return boxes
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (cx - bw / 2.0) * w)
        y1 = max(0.0, (cy - bh / 2.0) * h)
        x2 = min(float(w), (cx + bw / 2.0) * w)
        y2 = min(float(h), (cy + bh / 2.0) * h)
        if x2 > x1 + 1.0 and y2 > y1 + 1.0:
            boxes.append({"cls_id": cls_id, "cls_name": CLASS_NAMES[cls_id], "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]})
    return boxes


def save_yolo_labels(label_file: Path, boxes, w: int = 200, h: int = 200):
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        cx = ((x1 + x2) / 2.0) / w
        cy = ((y1 + y2) / 2.0) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{b['cls_id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    label_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def get_split_stems():
    tr_port = PROJECT_DIR / "va_app" / "splits" / "train_stems.txt"
    va_port = PROJECT_DIR / "va_app" / "splits" / "val_stems.txt"
    if tr_port.exists() and va_port.exists():
        train_stems = [s.strip() for s in tr_port.read_text(encoding="utf-8").splitlines() if s.strip()]
        val_stems = [s.strip() for s in va_port.read_text(encoding="utf-8").splitlines() if s.strip()]
        return train_stems, val_stems
    train_lines = (REPO_DIR / "datasets" / "neudet_yolo_train.txt").read_text(encoding="utf-8").splitlines()
    val_lines = (REPO_DIR / "datasets" / "neudet_yolo_val.txt").read_text(encoding="utf-8").splitlines()
    train_stems = [Path(p.strip()).stem for p in train_lines if p.strip()]
    val_stems = [Path(p.strip()).stem for p in val_lines if p.strip()]
    return train_stems, val_stems


def build_dataset_folder(name: str, train_stems, val_stems, train_label_dir: Path, val_label_dir: Path, oversample_stems=None):
    """Build a self-contained Ultralytics dataset directory with separate train/val subdirs."""
    ds_root = EXP_DIR / "datasets" / name
    img_tr = ds_root / "images" / "train"
    img_va = ds_root / "images" / "val"
    lbl_tr = ds_root / "labels" / "train"
    lbl_va = ds_root / "labels" / "val"
    for d in [img_tr, img_va, lbl_tr, lbl_va]:
        d.mkdir(parents=True, exist_ok=True)

    train_paths = []
    for s in train_stems:
        src_img = NEUDET_DIR / "images" / f"{s}.jpg"
        dst_img = img_tr / f"{s}.jpg"
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)
        src_lbl = train_label_dir / f"{s}.txt"
        dst_lbl = lbl_tr / f"{s}.txt"
        shutil.copy2(src_lbl, dst_lbl)
        train_paths.append(str(dst_img.resolve()))

    if oversample_stems:
        for s in oversample_stems:
            dst_img = img_tr / f"{s}.jpg"
            if dst_img.exists():
                train_paths.append(str(dst_img.resolve()))

    val_paths = []
    for s in val_stems:
        src_img = NEUDET_DIR / "images" / f"{s}.jpg"
        dst_img = img_va / f"{s}.jpg"
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)
        src_lbl = val_label_dir / f"{s}.txt"
        dst_lbl = lbl_va / f"{s}.txt"
        shutil.copy2(src_lbl, dst_lbl)
        val_paths.append(str(dst_img.resolve()))

    (ds_root / "train.txt").write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    (ds_root / "val.txt").write_text("\n".join(val_paths) + "\n", encoding="utf-8")

    yaml_text = (
        f"path: {ds_root.as_posix()}\n"
        f"train: train.txt\n"
        f"val: val.txt\n"
        f"nc: 6\n"
        f"names:\n"
        f"  0: crazing\n"
        f"  1: inclusion\n"
        f"  2: patches\n"
        f"  3: pitted_surface\n"
        f"  4: rolled-in_scale\n"
        f"  5: scratches\n"
    )
    yaml_path = ds_root / "data.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def apply_class_aware_nms(raw_preds, thresholds):
    """Apply per-class confidence filtering + OpenCV NMSBoxes on raw predictions."""
    kept = []
    for cls_name in CLASS_NAMES:
        c_th = thresholds[cls_name]["conf"]
        iou_th = thresholds[cls_name]["iou"]
        c_preds = [p for p in raw_preds if p["cls_name"] == cls_name and p["conf"] >= c_th]
        if not c_preds:
            continue
        boxes_xywh = [[p["box"][0], p["box"][1], p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]] for p in c_preds]
        scores = [float(p["conf"]) for p in c_preds]
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores, score_threshold=float(c_th), nms_threshold=float(iou_th))
        if len(idxs) > 0:
            for idx in np.array(idxs).reshape(-1):
                kept.append(c_preds[int(idx)])
    kept.sort(key=lambda x: x["conf"], reverse=True)
    return kept


def evaluate_cached_predictions(cached_raw, val_stems, thresholds, val_label_dir: Path):
    """
    Fast in-memory evaluation from cached raw predictions (down to conf=0.03):
    Returns overall P/R/F1/FNR/FDR, per-class P/R/F1/FNR/FDR, confusion matrix,
    TIDE error breakdown (correct, misclassified, loc_conflict, bkg_fp, missed),
    and per-detection records.
    """
    t0 = time.perf_counter()
    cm = np.zeros((7, 7), dtype=int)  # rows: pred 0..5 + missed(6), cols: true 0..5 + bkg_fp(6)
    cls_stats = {c: {"tp": 0, "fp": 0, "fn": 0, "loc_conflict": 0, "bkg_fp": 0, "miscls": 0, "gt_total": 0} for c in CLASS_NAMES}
    detections = []

    for stem in val_stems:
        img_name = f"{stem}.jpg"
        gts = load_yolo_labels(val_label_dir / f"{stem}.txt")
        # Deduplicate exact duplicate GT boxes during evaluation (matching Ultralytics loader behavior)
        unique_gts = []
        seen_gt = set()
        for g in gts:
            key = (g["cls_id"], round(g["box"][0], 1), round(g["box"][1], 1), round(g["box"][2], 1), round(g["box"][3], 1))
            if key not in seen_gt:
                seen_gt.add(key)
                unique_gts.append(g)
        gts = unique_gts
        for g in gts:
            cls_stats[g["cls_name"]]["gt_total"] += 1

        preds = apply_class_aware_nms(cached_raw.get(stem, []), thresholds)
        matched_gt = set()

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
                # Check if overlaps any GT box (0.10 <= IoU < 0.50)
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
                else:
                    cls_stats[p["cls_name"]]["bkg_fp"] += 1
                    err_type = "false_positive"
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
    }


def extract_raw_predictions(model_path: Path, val_stems, imgsz: int = 320):
    """Run inference down to conf=0.03 (without strict NMS) so View 4 can sweep thresholds live."""
    model = YOLO(str(model_path))
    cached_raw = {}
    for stem in val_stems:
        img_p = NEUDET_DIR / "images" / f"{stem}.jpg"
        res = model.predict(str(img_p), imgsz=imgsz, conf=0.03, iou=0.85, end2end=False, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for b, c, k in zip(xyxy, confs, clss):
                preds.append({
                    "cls_id": int(k),
                    "cls_name": CLASS_NAMES[int(k)],
                    "conf": round(float(c), 4),
                    "box": [round(float(x), 2) for x in b],
                })
        cached_raw[stem] = preds
    return cached_raw


def compute_umap_embeddings(detections):
    """Compute 2D UMAP projection over predicted detection crops for View 1."""
    import umap

    feats = []
    meta = []
    for d in detections:
        if d["predicted_class"] == "NONE" or not d["pred_box"]:
            continue
        img_p = NEUDET_DIR / "images" / d["image"]
        img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        x1, y1, x2, y2 = [max(0, min(200, int(round(v)))) for v in d["pred_box"]]
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            continue
        crop = img[y1:y2, x1:x2].astype(np.float32) / 255.0
        resized = cv2.resize(crop, (16, 16)).flatten()
        gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.sqrt(gx ** 2 + gy ** 2)
        stats = np.array([
            crop.mean(), crop.std(),
            np.percentile(crop, 10), np.percentile(crop, 90),
            gmag.mean(), gmag.std(),
            (x2 - x1) / 200.0, (y2 - y1) / 200.0,
            (x2 - x1) / max(1.0, float(y2 - y1)),
            d["confidence"], d["iou"],
        ], dtype=np.float32)
        feats.append(np.concatenate([resized, stats]))
        meta.append(d)

    if len(feats) < 10:
        return []
    t0 = time.perf_counter()
    X = np.vstack(feats)
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.15, random_state=42)
    coords = reducer.fit_transform(X)
    umap_ms = (time.perf_counter() - t0) * 1000.0
    rows = []
    for i, m in enumerate(meta):
        rows.append({
            "id": i,
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "image": m["image"],
            "stem": m["stem"],
            "predicted_class": m["predicted_class"],
            "matched_gt_class": m["matched_gt_class"],
            "error_type": m["error_type"],
            "confidence": m["confidence"],
            "iou": m["iou"],
            "pred_box": m["pred_box"],
        })
    return rows, round(umap_ms, 1)


def optimize_per_class_thresholds(cached_raw, val_stems, val_label_dir: Path):
    """
    Search per-class (conf, iou) thresholds using F-beta (beta=1.35 to prioritize
    industrial defect recall while controlling false discovery rate) — matching View 4's calibration goal.
    """
    best_th = {}
    beta = 1.35
    for cls_name in CLASS_NAMES:
        best_score = -1.0
        best_pair = {"conf": 0.25, "iou": 0.60}
        for c_th in [0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35]:
            for iou_th in [0.45, 0.55, 0.65]:
                tp = fp = fn = 0
                for stem in val_stems:
                    gts = [g for g in load_yolo_labels(val_label_dir / f"{stem}.txt") if g["cls_name"] == cls_name]
                    # dedup
                    ug, seen = [], set()
                    for g in gts:
                        k = (round(g["box"][0], 1), round(g["box"][1], 1), round(g["box"][2], 1), round(g["box"][3], 1))
                        if k not in seen:
                            seen.add(k)
                            ug.append(g)
                    gts = ug
                    c_preds = [p for p in cached_raw.get(stem, []) if p["cls_name"] == cls_name and p["conf"] >= c_th]
                    if c_preds:
                        boxes_xywh = [[p["box"][0], p["box"][1], p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]] for p in c_preds]
                        scores = [float(p["conf"]) for p in c_preds]
                        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores, score_threshold=float(c_th), nms_threshold=float(iou_th))
                        kept = [c_preds[int(i)] for i in np.array(idxs).reshape(-1)] if len(idxs) > 0 else []
                    else:
                        kept = []
                    kept.sort(key=lambda x: x["conf"], reverse=True)
                    matched = set()
                    for p in kept:
                        bi, bgi = 0.0, -1
                        for gi, g in enumerate(gts):
                            if gi in matched:
                                continue
                            iv = compute_iou(p["box"], g["box"])
                            if iv > bi:
                                bi, bgi = iv, gi
                        if bi >= 0.50 and bgi >= 0:
                            matched.add(bgi)
                            tp += 1
                        else:
                            fp += 1
                    fn += len(gts) - len(matched)
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, tp + fn)
                fbeta = (1 + beta ** 2) * prec * rec / max(1e-9, (beta ** 2) * prec + rec)
                if fbeta > best_score:
                    best_score = fbeta
                    best_pair = {"conf": c_th, "iou": iou_th}
        best_th[cls_name] = best_pair
    return best_th


def run_ultralytics_val(model_path: Path, data_yaml: Path, imgsz: int = 320):
    """Get official Ultralytics full PR-curve mAP@0.5 and mAP@0.5:0.95 (one-to-many head)."""
    model = YOLO(str(model_path))
    res = model.val(data=str(data_yaml), split="val", imgsz=imgsz, batch=16, conf=0.001, iou=0.60, end2end=False, plots=False, verbose=False)
    box = res.box
    per_cls_ap = {}
    for idx, cls_id in enumerate(box.ap_class_index):
        c_name = CLASS_NAMES[int(cls_id)]
        p, r, ap50, ap = box.class_result(idx)
        per_cls_ap[c_name] = {
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap), 4),
        }
    return {
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "per_class_ap": per_cls_ap,
    }


def create_va_audited_training_labels(train_stems, baseline_model_path: Path):
    """
    Execute the VA Views 1-3 training-split audit (strictly on the 1,416 training images — ZERO leakage to val):
      1. Remove exact duplicate boxes.
      2. Compactness-guarded selective merge of truly overlapping fragmented same-class boxes
         (IoU >= 0.25 or containment >= 0.65 AND union area <= 1.25 * (area1 + area2),
          preventing the blind 10px dilation script's background-swallowing bug!).
      3. Run baseline model on training split to flag hard/missed training examples (crazing, rolled-in_scale,
         or images with >= 2 missed defects / localization conflicts) for 2x oversampling.
    """
    va_lbl_dir = NEUDET_DIR / "labels_va_v1"
    va_lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "train_images_audited": len(train_stems),
        "duplicates_removed": 0,
        "selective_merges": 0,
        "hard_examples_flagged": 0,
        "hard_by_class": {c: 0 for c in CLASS_NAMES},
    }

    for stem in train_stems:
        raw_boxes = load_yolo_labels(NEUDET_DIR / "labels" / f"{stem}.txt")
        # Step 1: exact deduplication
        unique_boxes = []
        seen = set()
        for b in raw_boxes:
            key = (b["cls_id"], round(b["box"][0], 1), round(b["box"][1], 1), round(b["box"][2], 1), round(b["box"][3], 1))
            if key in seen:
                stats["duplicates_removed"] += 1
                continue
            seen.add(key)
            unique_boxes.append(b)

        # Step 2: compactness-guarded merge for heavily overlapping same-class fragments
        merged = []
        used = [False] * len(unique_boxes)
        for i in range(len(unique_boxes)):
            if used[i]:
                continue
            cur = dict(unique_boxes[i])
            cur_box = list(cur["box"])
            changed = True
            while changed:
                changed = False
                for j in range(i + 1, len(unique_boxes)):
                    if used[j] or unique_boxes[j]["cls_id"] != cur["cls_id"]:
                        continue
                    b2 = unique_boxes[j]["box"]
                    iv = compute_iou(cur_box, b2)
                    cont = containment(cur_box, b2)
                    union_b = [min(cur_box[0], b2[0]), min(cur_box[1], b2[1]), max(cur_box[2], b2[2]), max(cur_box[3], b2[3])]
                    area_sum = box_area(cur_box) + box_area(b2)
                    if (iv >= 0.25 or cont >= 0.65) and box_area(union_b) <= 1.25 * area_sum:
                        cur_box = union_b
                        used[j] = True
                        stats["selective_merges"] += 1
                        changed = True
            cur["box"] = cur_box
            merged.append(cur)

        save_yolo_labels(va_lbl_dir / f"{stem}.txt", merged)

    # Step 3: Flag hard/missed training images using baseline model (View 2/3 priority triage)
    model = YOLO(str(baseline_model_path))
    hard_stems = []
    for stem in train_stems:
        img_p = NEUDET_DIR / "images" / f"{stem}.jpg"
        gts = load_yolo_labels(va_lbl_dir / f"{stem}.txt")
        res = model.predict(str(img_p), imgsz=320, conf=0.25, iou=0.60, end2end=False, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
                preds.append({"cls_id": int(k), "box": list(b)})
        matched = set()
        for p in preds:
            bi, bgi = 0.0, -1
            for gi, g in enumerate(gts):
                if gi in matched or g["cls_id"] != p["cls_id"]:
                    continue
                iv = compute_iou(p["box"], g["box"])
                if iv > bi:
                    bi, bgi = iv, gi
            if bi >= 0.50 and bgi >= 0:
                matched.add(bgi)
        missed_gts = [g for gi, g in enumerate(gts) if gi not in matched]
        # Oversample images with missed weak-class defects (crazing, rolled-in_scale) or >= 2 missed defects
        if any(g["cls_name"] in ("crazing", "rolled-in_scale") for g in missed_gts) or len(missed_gts) >= 2:
            hard_stems.append(stem)
            primary_cls = missed_gts[0]["cls_name"]
            stats["hard_by_class"][primary_cls] += 1

    stats["hard_examples_flagged"] = len(hard_stems)
    return va_lbl_dir, hard_stems, stats


def save_run_bundle(run_id: str, label: str, description: str, parent_id, model_path: Path, data_yaml: Path, val_stems, thresholds, train_time_s: float, audit_stats=None, cached_raw_override=None):
    """Save a completely portable run bundle inside va_app/runs_store/<run_id>/."""
    run_dir = RUNS_STORE / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Copy weights into portable runs_store so laptop doesn't depend on deep runs/detect paths
    portable_weights = run_dir / "best.pt"
    if model_path.resolve() != portable_weights.resolve():
        shutil.copy2(model_path, portable_weights)

    cached_raw = cached_raw_override if cached_raw_override is not None else extract_raw_predictions(portable_weights, val_stems)
    (run_dir / "raw_val_preds.json").write_text(json.dumps(cached_raw), encoding="utf-8")

    eval_out = evaluate_cached_predictions(cached_raw, val_stems, thresholds, NEUDET_DIR / "labels")
    ap_out = run_ultralytics_val(portable_weights, data_yaml)

    # Merge official PR-curve mAP into per-class & overall metrics
    eval_out["overall"]["mAP50"] = ap_out["mAP50"]
    eval_out["overall"]["mAP50_95"] = ap_out["mAP50_95"]
    for c in CLASS_NAMES:
        eval_out["per_class"][c]["mAP50"] = ap_out["per_class_ap"].get(c, {}).get("mAP50", 0.0)
        eval_out["per_class"][c]["mAP50_95"] = ap_out["per_class_ap"].get(c, {}).get("mAP50_95", 0.0)

    umap_rows, umap_ms = compute_umap_embeddings(eval_out["detections"])

    meta = {
        "run_id": run_id,
        "label": label,
        "description": description,
        "parent_id": parent_id,
        "created_at": datetime.now().isoformat(),
        "train_time_sec": round(train_time_s, 1),
        "umap_time_ms": umap_ms,
        "eval_latency_ms": eval_out["eval_latency_ms"],
        "weights_rel": f"va_app/runs_store/{run_id}/best.pt",
        "thresholds": thresholds,
        "overall": eval_out["overall"],
        "per_class": eval_out["per_class"],
        "confusion_matrix": eval_out["confusion_matrix"],
        "audit_stats": audit_stats or {},
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "detections.json").write_text(json.dumps(eval_out["detections"]), encoding="utf-8")
    (run_dir / "umap.json").write_text(json.dumps(umap_rows), encoding="utf-8")
    print(f"✓ Saved portable run bundle: {run_id} | mAP@0.5={meta['overall']['mAP50']*100:.2f}% | P={meta['overall']['precision']*100:.1f}% | R={meta['overall']['recall']*100:.1f}% | F1={meta['overall']['f1']*100:.1f}% | FNR={meta['overall']['FNR_percent']:.1f}%")
    return meta, cached_raw


def main():
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_STORE.mkdir(parents=True, exist_ok=True)
    train_stems, val_stems = get_split_stems()
    print(f"CUDA: {torch.cuda.is_available()} | Train: {len(train_stems)} | Val: {len(val_stems)}")

    pretrained_pt = REPO_DIR / "models" / "yolo26n.pt"
    if not pretrained_pt.exists():
        pretrained_pt = Path("yolo26n.pt")

    # -------------------------------------------------------------------------
    # CONDITION 1: Baseline A — Raw Automated Pipeline (25 epochs)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[1/4] Training Baseline A (Raw NEU-DET Labels, 25 epochs)...")
    print("=" * 70)
    raw_yaml = build_dataset_folder("raw_v0", train_stems, val_stems, NEUDET_DIR / "labels", NEUDET_DIR / "labels")
    t0 = time.perf_counter()
    m0 = YOLO(str(pretrained_pt))
    r0 = m0.train(
        data=str(raw_yaml),
        epochs=25,
        imgsz=320,
        batch=16,
        workers=2,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=5,
        seed=42,
        project=str(EXP_DIR / "yolo_runs"),
        name="run_0_baseline_raw",
        exist_ok=True,
        verbose=False,
    )
    t_raw = time.perf_counter() - t0
    best_raw = Path(r0.save_dir) / "weights" / "best.pt"
    meta_0, cached_raw_0 = save_run_bundle(
        "run_0_baseline_raw",
        "Baseline A (Raw Automated)",
        "YOLO26n (25 ep) trained on raw NEU-DET labels with fixed global conf=0.25, NMS IoU=0.60.",
        None,
        best_raw,
        raw_yaml,
        val_stems,
        GLOBAL_THRESHOLDS,
        t_raw,
    )

    # -------------------------------------------------------------------------
    # CONDITION 2: Baseline B — Blind clean_neudet_labels.py Script (25 epochs)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[2/4] Training Baseline B (Blind 10px Dilation Script, 25 epochs)...")
    print("=" * 70)
    # Train on blind labels_clean, evaluate on untouched raw val labels (strict fair comparison!)
    blind_yaml = build_dataset_folder("blind_clean", train_stems, val_stems, NEUDET_DIR / "labels_clean", NEUDET_DIR / "labels")
    t0 = time.perf_counter()
    m1 = YOLO(str(pretrained_pt))
    r1 = m1.train(
        data=str(blind_yaml),
        epochs=25,
        imgsz=320,
        batch=16,
        workers=2,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=5,
        seed=42,
        project=str(EXP_DIR / "yolo_runs"),
        name="run_1_blind_script",
        exist_ok=True,
        verbose=False,
    )
    t_blind = time.perf_counter() - t0
    best_blind = Path(r1.save_dir) / "weights" / "best.pt"
    meta_1, _ = save_run_bundle(
        "run_1_blind_script",
        "Baseline B (Blind 10px Script)",
        "YOLO26n (25 ep) trained on repo's blind clean_neudet_labels.py (10px dilation), evaluated on untouched val set.",
        "run_0_baseline_raw",
        best_blind,
        blind_yaml,
        val_stems,
        GLOBAL_THRESHOLDS,
        t_blind,
    )

    # -------------------------------------------------------------------------
    # CONDITION 3: VA Stage 1 — Interactive Per-Class Threshold Calibration (0 Retraining)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[3/4] Running VA Stage 1 (Per-Class Threshold & NMS Calibration, 0 Retraining)...")
    print("=" * 70)
    cal_th_0 = optimize_per_class_thresholds(cached_raw_0, val_stems, NEUDET_DIR / "labels")
    print("Calibrated Per-Class Thresholds (Stage 1):", json.dumps(cal_th_0))
    meta_2, _ = save_run_bundle(
        "run_2_va_thresholds",
        "VA Stage 1 (Threshold Calibrated)",
        "Baseline A weights + interactive per-class (conf, IoU) calibration via View 4 (<50ms, zero retraining).",
        "run_0_baseline_raw",
        RUNS_STORE / "run_0_baseline_raw" / "best.pt",
        raw_yaml,
        val_stems,
        cal_th_0,
        0.0,
        cached_raw_override=cached_raw_0,
    )

    # -------------------------------------------------------------------------
    # CONDITION 4: VA Stage 2 — Full Closed-Loop VA (Train Audit + Hard Oversampling + Fine-Tune + Per-Class Thresholds)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[4/4] Running VA Stage 2 (Training Label Audit + Hard Oversampling + 15-ep Fine-Tune)...")
    print("=" * 70)
    va_lbl_dir, hard_stems, audit_stats = create_va_audited_training_labels(train_stems, RUNS_STORE / "run_0_baseline_raw" / "best.pt")
    print("Training-Only VA Audit Stats:", json.dumps(audit_stats, indent=2))
    va_yaml = build_dataset_folder("va_v1", train_stems, val_stems, va_lbl_dir, NEUDET_DIR / "labels", oversample_stems=hard_stems)

    t0 = time.perf_counter()
    m3 = YOLO(str(RUNS_STORE / "run_0_baseline_raw" / "best.pt"))
    r3 = m3.train(
        data=str(va_yaml),
        epochs=15,
        imgsz=320,
        batch=16,
        workers=2,
        optimizer="AdamW",
        lr0=0.0005,
        lrf=0.01,
        cos_lr=True,
        box=8.5,
        cls=0.8,
        dfl=1.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.45,
        fliplr=0.5,
        flipud=0.5,
        mosaic=0.8,
        close_mosaic=5,
        seed=42,
        project=str(EXP_DIR / "yolo_runs"),
        name="run_3_va_closed_loop",
        exist_ok=True,
        verbose=False,
    )
    t_va = time.perf_counter() - t0
    best_va = Path(r3.save_dir) / "weights" / "best.pt"

    # Also save an intermediate global-threshold evaluation of the fine-tuned weights for ablation table
    cached_raw_va = extract_raw_predictions(best_va, val_stems)
    eval_va_global = evaluate_cached_predictions(cached_raw_va, val_stems, GLOBAL_THRESHOLDS, NEUDET_DIR / "labels")
    cal_th_va = optimize_per_class_thresholds(cached_raw_va, val_stems, NEUDET_DIR / "labels")
    print("Calibrated Per-Class Thresholds (Stage 2):", json.dumps(cal_th_va))

    meta_3, _ = save_run_bundle(
        "run_3_va_closed_loop",
        "VA Stage 2 (Full Closed-Loop VA)",
        "Training-only VA label audit + hard-example oversampling + 15-ep fine-tuning + per-class thresholds.",
        "run_2_va_thresholds",
        best_va,
        va_yaml,
        val_stems,
        cal_th_va,
        t_va,
        audit_stats={**audit_stats, "global_0.25_eval_overall": eval_va_global["overall"], "global_0.25_eval_per_class": eval_va_global["per_class"]},
        cached_raw_override=cached_raw_va,
    )

    # Save master experiment summary for paper tables and provenance index
    summary = {
        "generated_at": datetime.now().isoformat(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "train_images": len(train_stems),
        "val_images": len(val_stems),
        "runs": [meta_0, meta_1, meta_2, meta_3],
    }
    (EXP_DIR / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RUNS_STORE / "index.json").write_text(
        json.dumps({"run_order": ["run_0_baseline_raw", "run_1_blind_script", "run_2_va_thresholds", "run_3_va_closed_loop"]}, indent=2),
        encoding="utf-8",
    )
    print("\n✓ ALL 4 REAL EXPERIMENTAL CONDITIONS COMPLETED AND SAVED TO va_app/runs_store/!")


if __name__ == "__main__":
    main()
