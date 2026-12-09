"""
Luminance (Y-Channel) Histogram & CDF Visualization Generator.
Produces 3x3 comparison panels across daytime, dawn/dusk, and night samples
for Baseline vs. CLAHE and 2-bit Quantization vs. 2-bit + Filter + CLAHE.
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from run_inference import ImagePreprocessor

CONDITIONS = [
    ("1_Siang", "Siang (daytime)"),
    ("2_Senja", "Senja/Fajar (dawn/dusk)"),
    ("3_Malam", "Malam (night)"),
]


def calc_y_hist_cdf(img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 256-bin histogram and cumulative distribution on YUV luminance (Y)."""
    y_channel = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV)[:, :, 0]
    hist, _ = np.histogram(y_channel.ravel(), bins=256, range=(0, 256))
    return hist, hist.cumsum()


def build_panel(raw_images: dict[str, np.ndarray], before_fn, after_fn,
                before_lbl: str, after_lbl: str, title: str, out_png: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15, 9.5), dpi=180)
    fig.patch.set_facecolor("white")
    x = np.arange(256)

    for row_idx, (folder_key, cond_label) in enumerate(CONDITIONS):
        raw = raw_images[folder_key]
        h_bef, cdf_bef = calc_y_hist_cdf(before_fn(raw))
        h_aft, cdf_aft = calc_y_hist_cdf(after_fn(raw))

        # Column 1: Overlaid Histograms
        ax0 = axes[row_idx, 0]
        ax0.plot(x, h_bef, color="#1f77b4", lw=1.4, label=before_lbl)
        ax0.fill_between(x, h_bef, color="#1f77b4", alpha=0.18)
        ax0.plot(x, h_aft, color="#d95f02", lw=1.4, label=after_lbl)
        ax0.fill_between(x, h_aft, color="#d95f02", alpha=0.18)
        ax0.set_ylabel(f"{cond_label}\nPixel Count", fontsize=9.5, fontweight="bold")
        ax0.set_xlim(0, 255)
        ax0.grid(True, linestyle="--", alpha=0.35)
        ax0.legend(loc="upper right", fontsize=8)
        if row_idx == 0:
            ax0.set_title("1. Luminance Histogram (Y)", fontsize=11, fontweight="bold")
        if row_idx == 2:
            ax0.set_xlabel("Pixel Intensity (0-255)", fontsize=9)

        # Column 2: CDF Before
        ax1 = axes[row_idx, 1]
        ax1.plot(x, cdf_bef, color="#1f77b4", lw=2.0, label=f"CDF {before_lbl}")
        ax1.plot([0, 255], [0, cdf_bef[-1]], color="gray", ls="--", lw=1.0, alpha=0.6, label="Ideal Linear")
        ax1.set_xlim(0, 255)
        ax1.set_ylim(0, cdf_bef[-1] * 1.05)
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="upper left", fontsize=8)
        if row_idx == 0:
            ax1.set_title(f"2. CDF Before ({before_lbl})", fontsize=11, fontweight="bold")
        if row_idx == 2:
            ax1.set_xlabel("Pixel Intensity (0-255)", fontsize=9)

        # Column 3: CDF After
        ax2 = axes[row_idx, 2]
        ax2.plot(x, cdf_aft, color="#2ca02c", lw=2.0, label=f"CDF {after_lbl}")
        ax2.plot([0, 255], [0, cdf_aft[-1]], color="gray", ls="--", lw=1.0, alpha=0.6, label="Ideal Linear")
        ax2.set_xlim(0, 255)
        ax2.set_ylim(0, cdf_aft[-1] * 1.05)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="upper left", fontsize=8)
        if row_idx == 0:
            ax2.set_title(f"3. CDF After ({after_lbl})", fontsize=11, fontweight="bold")
        if row_idx == 2:
            ax2.set_xlabel("Pixel Intensity (0-255)", fontsize=9)

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[OK] Saved {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Histogram & CDF comparison charts.")
    parser.add_argument("--day-img", required=True, help="Raw daytime image path")
    parser.add_argument("--dusk-img", required=True, help="Raw dawn/dusk image path")
    parser.add_argument("--night-img", required=True, help="Raw night image path")
    parser.add_argument("--out-dir", default="assets", help="Output directory for PNG charts")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_images = {
        "1_Siang": cv2.cvtColor(cv2.imread(args.day_img), cv2.COLOR_BGR2RGB),
        "2_Senja": cv2.cvtColor(cv2.imread(args.dusk_img), cv2.COLOR_BGR2RGB),
        "3_Malam": cv2.cvtColor(cv2.imread(args.night_img), cv2.COLOR_BGR2RGB),
    }

    build_panel(
        raw_images,
        before_fn=lambda im: im,
        after_fn=ImagePreprocessor.histogram_equalization,
        before_lbl="1_Baseline",
        after_lbl="3_HE (CLAHE)",
        title="Analisis Histogram & CDF Luminansi (Y): 1_Baseline vs 3_HE (CLAHE)",
        out_png=out_dir / "Histogram_CDF_Baseline_vs_3HE.png",
    )
    build_panel(
        raw_images,
        before_fn=lambda im: ImagePreprocessor.quantize(im, 2),
        after_fn=lambda im: ImagePreprocessor.histogram_equalization(
            ImagePreprocessor.apply_filter(ImagePreprocessor.quantize(im, 2))
        ),
        before_lbl="Kuant_2bit",
        after_lbl="Kuant_2bit_Filter_HE",
        title="Analisis Histogram & CDF Luminansi (Y): Kuant_2bit vs Kuant_2bit_Filter_HE",
        out_png=out_dir / "Histogram_CDF_Kuant2bit_vs_Kuant2bitFilterHE.png",
    )


if __name__ == "__main__":
    main()
