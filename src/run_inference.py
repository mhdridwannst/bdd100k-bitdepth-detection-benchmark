"""
31-Scenario Object Detection Inference Pipeline on BDD100K Validation Set.
Applies bit-depth quantization (2-8 bit), bilateral filtering, and YUV-CLAHE
before running pre-trained Faster R-CNN (MMDetection) inference.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from mmdet.apis import init_detector, inference_detector


class ImagePreprocessor:
    """Classical image preprocessing operators for robustness benchmarking."""

    @staticmethod
    def quantize(image: np.ndarray, bits: int) -> np.ndarray:
        """Uniform RGB bit-depth quantization to 2^bits levels."""
        levels = 2 ** bits
        factor = 256.0 / levels
        return (np.floor(image / factor) * (255.0 / (levels - 1))).astype(np.uint8)

    @staticmethod
    def apply_filter(image: np.ndarray) -> np.ndarray:
        """Edge-preserving bilateral filter."""
        return cv2.bilateralFilter(image, d=5, sigmaColor=75, sigmaSpace=75)

    @staticmethod
    def histogram_equalization(image: np.ndarray) -> np.ndarray:
        """YUV-space CLAHE applied exclusively to the luminance (Y) channel."""
        yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)


def build_scenarios() -> dict:
    """Construct all 31 benchmark preprocessing pipelines."""
    scenarios = {
        "1_Baseline": lambda img: img,
        "2_Filter": lambda img: ImagePreprocessor.apply_filter(img),
        "3_HE": lambda img: ImagePreprocessor.histogram_equalization(img),
    }
    for b in range(2, 9):
        scenarios[f"Kuant_{b}bit"] = (
            lambda img, bits=b: ImagePreprocessor.quantize(img, bits)
        )
        scenarios[f"Kuant_{b}bit_Filter"] = (
            lambda img, bits=b: ImagePreprocessor.apply_filter(
                ImagePreprocessor.quantize(img, bits)
            )
        )
        scenarios[f"Filter_Kuant_{b}bit"] = (
            lambda img, bits=b: ImagePreprocessor.quantize(
                ImagePreprocessor.apply_filter(img), bits
            )
        )
        scenarios[f"Kuant_{b}bit_Filter_HE"] = (
            lambda img, bits=b: ImagePreprocessor.histogram_equalization(
                ImagePreprocessor.apply_filter(ImagePreprocessor.quantize(img, bits))
            )
        )
    return scenarios


def run_benchmark(args: argparse.Namespace) -> None:
    img_dir = Path(args.val_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(img_dir.glob("*.jpg"))
    print(f"[-] Found {len(img_paths)} validation images in {img_dir}")

    model = init_detector(args.config, args.checkpoint, device=args.device)
    scenarios = build_scenarios()

    for sc_name, preprocess_fn in scenarios.items():
        out_json = out_dir / f"pred_{sc_name}.json"
        if out_json.exists() and not args.overwrite:
            print(f"[SKIP] {sc_name} already completed.")
            continue

        preds = {}
        for img_path in tqdm(img_paths, desc=f"Infer {sc_name}"):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            processed_bgr = cv2.cvtColor(preprocess_fn(rgb), cv2.COLOR_RGB2BGR)

            result = inference_detector(model, processed_bgr)
            inst = result.pred_instances
            preds[img_path.name] = {
                "boxes": inst.bboxes.cpu().numpy().tolist(),
                "scores": inst.scores.cpu().numpy().tolist(),
                "labels": inst.labels.cpu().numpy().tolist(),
            }

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(preds, f)
        print(f"[OK] Saved {out_json.name} ({len(preds)} images)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 31-scenario BDD100K inference.")
    parser.add_argument("--val-dir", required=True, help="Path to BDD100K val images folder")
    parser.add_argument("--config", required=True, help="MMDetection model config (.py)")
    parser.add_argument("--checkpoint", required=True, help="Model weights (.pth)")
    parser.add_argument("--out-dir", default="Metrik_JSON", help="Directory for JSON predictions")
    parser.add_argument("--device", default="cuda:0", help="Compute device (e.g., cuda:0 or cpu)")
    parser.add_argument("--overwrite", action="store_true", help="Re-run completed scenarios")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
