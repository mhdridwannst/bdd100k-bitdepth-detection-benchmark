"""
COCO mAP Evaluation & 6-Sheet Benchmark Report Generator for BDD100K.
Evaluates all 31 scenario prediction JSONs against official BDD100K ground truth
using pycocotools and exports CSV + multi-sheet Excel reports.
"""

import argparse
import contextlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

BDD100K_CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus",
    "train", "motorcycle", "bicycle", "traffic light", "traffic sign",
]


def build_coco_gt(gt_json_path: Path) -> tuple[COCO, dict[str, int]]:
    """Convert BDD100K validation JSON into an in-memory COCO ground-truth object."""
    with open(gt_json_path, "r", encoding="utf-8") as f:
        raw_gt = json.load(f)

    cat_map = {name: idx for idx, name in enumerate(BDD100K_CLASSES)}
    images, annotations = [], []
    name_to_id = {}
    ann_id = 1

    for img_id, item in enumerate(raw_gt, start=1):
        img_name = item["name"]
        name_to_id[img_name] = img_id
        images.append({"id": img_id, "file_name": img_name, "width": 1280, "height": 720})

        for lb in item.get("labels") or []:
            if "box2d" not in lb or lb.get("category") not in cat_map:
                continue
            b = lb["box2d"]
            w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
            if w <= 0 or h <= 0:
                continue
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_map[lb["category"]],
                "bbox": [b["x1"], b["y1"], w, h],
                "area": w * h,
                "iscrowd": 0,
            })
            ann_id += 1

    coco_gt = COCO()
    coco_gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": n} for i, n in enumerate(BDD100K_CLASSES)],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()

    print(f"[-] Ground Truth ready: {len(images)} images, {len(annotations)} objects, {len(BDD100K_CLASSES)} classes.")
    return coco_gt, name_to_id


def evaluate_predictions(coco_gt: COCO, name_to_id: dict[str, int], pred_json: Path) -> dict:
    """Compute COCO mAP metrics and descriptive detection stats for a single scenario."""
    with open(pred_json, "r", encoding="utf-8") as f:
        preds = json.load(f)

    valid_preds = {k: v for k, v in preds.items() if k in name_to_id}
    coco_dt_list = []
    all_scores = []

    for img_name, det in valid_preds.items():
        img_id = name_to_id[img_name]
        for box, score, label in zip(det["boxes"], det["scores"], det["labels"]):
            x1, y1, x2, y2 = box
            all_scores.append(score)
            coco_dt_list.append({
                "image_id": img_id,
                "category_id": int(label),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(score),
            })

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(coco_dt_list)
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    s = evaluator.stats
    total_img = len(valid_preds)
    total_det = len(all_scores)
    return {
        "Skenario": pred_json.stem.replace("pred_", "", 1),
        "Total_Gambar": total_img,
        "Total_Deteksi": total_det,
        "Rata2_Objek_per_Gambar": round(total_det / max(total_img, 1), 2),
        "Rata2_Confidence": round(float(np.mean(all_scores)) if all_scores else 0.0, 4),
        "mAP_50_95 (%)": round(s[0] * 100, 2),
        "AP50 (%)": round(s[1] * 100, 2),
        "AP75 (%)": round(s[2] * 100, 2),
        "AP_Small (%)": round(s[3] * 100, 2),
        "AP_Medium (%)": round(s[4] * 100, 2),
        "AP_Large (%)": round(s[5] * 100, 2),
    }


def export_reports(df: pd.DataFrame, out_dir: Path) -> None:
    """Save master CSV and structured 6-sheet Excel report."""
    csv_path = out_dir / "Rekap_Lengkap_mAP.csv"
    xlsx_path = out_dir / "Hasil_6Sheet_BDD100K.xlsx"
    df.to_csv(csv_path, index=False)

    def bit_sort_key(name: str) -> tuple[int, int]:
        if name == "1_Baseline":
            return (0, 0)
        m = re.search(r"(\d+)bit", name)
        return (1, int(m.group(1))) if m else (1, 99)

    sheet_filters = {
        "Baseline Kuantisasi": lambda s: s == "1_Baseline" or bool(re.fullmatch(r"Kuant_\d+bit", s)),
        "Baseline Filter": lambda s: s in ("1_Baseline", "2_Filter"),
        "Baseline + K + F": lambda s: s == "1_Baseline" or bool(re.fullmatch(r"Kuant_\d+bit_Filter", s)),
        "Baseline + F + K": lambda s: s == "1_Baseline" or bool(re.fullmatch(r"Filter_Kuant_\d+bit", s)),
        "Baseline + Histogram": lambda s: s in ("1_Baseline", "3_HE"),
        "Baseline + K + F + Histogram": lambda s: s == "1_Baseline" or bool(re.fullmatch(r"Kuant_\d+bit_Filter_HE", s)),
    }

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sheet_name, cond in sheet_filters.items():
            sub = df[df["Skenario"].apply(cond)].copy()
            sub["_ord"] = sub["Skenario"].apply(bit_sort_key)
            sub = sub.sort_values("_ord").drop(columns=["_ord"])
            sub.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"[DONE] Saved {csv_path} and {xlsx_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 31 BDD100K scenarios using pycocotools.")
    parser.add_argument("--gt-json", required=True, help="Path to bdd100k_labels_images_val.json")
    parser.add_argument("--pred-dir", default="Metrik_JSON", help="Directory containing pred_*.json files")
    parser.add_argument("--out-dir", default="results", help="Output directory for CSV & Excel")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    coco_gt, name_to_id = build_coco_gt(Path(args.gt_json))
    rows = []
    for jf in sorted(Path(args.pred_dir).glob("pred_*.json")):
        res = evaluate_predictions(coco_gt, name_to_id, jf)
        rows.append(res)
        print(f"[OK] {res['Skenario']:22s} | mAP: {res['mAP_50_95 (%)']:5.2f}% | AP50: {res['AP50 (%)']:5.2f}%")

    export_reports(pd.DataFrame(rows), out_dir)


if __name__ == "__main__":
    main()
