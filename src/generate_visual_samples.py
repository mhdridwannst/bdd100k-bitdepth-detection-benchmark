"""
Balanced Qualitative Visualization Generator for BDD100K.
Selects representative scenes across all three official BDD100K time-of-day
categories (daytime, dawn/dusk, night) and renders bounding boxes from cached JSONs.
"""

import argparse
import json
from pathlib import Path

import cv2
from run_inference import build_scenarios
from evaluate_coco_map import BDD100K_CLASSES


TARGET_CONDITIONS = {
    "daytime": ("1_Siang", 1),
    "dawn/dusk": ("2_Senja", 1),
    "night": ("3_Malam", 1),
}


def select_balanced_images(gt_json: Path, val_dir: Path) -> list[tuple[str, str, Path]]:
    """Select dense (12-25 objects) validation images balanced across time-of-day."""
    with open(gt_json, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    val_map = {p.name: p for p in val_dir.glob("*.jpg")}
    selected = []

    for tod, (folder_label, qty) in TARGET_CONDITIONS.items():
        picked = 0
        for item in gt_data:
            name = item.get("name", "")
            attrs = item.get("attributes") or {}
            boxes = [lb for lb in (item.get("labels") or []) if "box2d" in lb]
            if name in val_map and attrs.get("timeofday") == tod and 12 <= len(boxes) <= 25:
                selected.append((folder_label, name, val_map[name]))
                picked += 1
                if picked >= qty:
                    break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate balanced BDD100K visual samples.")
    parser.add_argument("--gt-json", required=True, help="Path to bdd100k_labels_images_val.json")
    parser.add_argument("--val-dir", required=True, help="Path to BDD100K val images folder")
    parser.add_argument("--pred-dir", default="Metrik_JSON", help="Directory containing pred_*.json")
    parser.add_argument("--out-dir", default="Sampel_Visualisasi_Seimbang", help="Output folder")
    parser.add_argument("--score-thr", type=float, default=0.5, help="Visualization score threshold")
    args = parser.parse_args()

    selected = select_balanced_images(Path(args.gt_json), Path(args.val_dir))
    raw_rgb = {
        nm: cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        for _, nm, path in selected
    }

    scenarios = build_scenarios()
    out_root = Path(args.out_dir)

    for sc_name, fn in scenarios.items():
        jf = Path(args.pred_dir) / f"pred_{sc_name}.json"
        if not jf.exists():
            continue
        with open(jf, "r", encoding="utf-8") as f:
            preds = json.load(f)

        for folder_label, img_name, _ in selected:
            sub_dir = out_root / folder_label
            sub_dir.mkdir(parents=True, exist_ok=True)

            vis = cv2.cvtColor(fn(raw_rgb[img_name]), cv2.COLOR_RGB2BGR)
            det = preds.get(img_name, {"boxes": [], "scores": [], "labels": []})

            for box, sc, lb in zip(det["boxes"], det["scores"], det["labels"]):
                if sc >= args.score_thr:
                    x1, y1, x2, y2 = map(int, box)
                    cname = BDD100K_CLASSES[lb] if lb < len(BDD100K_CLASSES) else str(lb)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        vis, f"{cname}: {sc:.2f}", (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                    )

            cv2.imwrite(str(sub_dir / f"{sc_name}_{img_name}"), vis)
        print(f"[OK] Rendered {sc_name}")


if __name__ == "__main__":
    main()
