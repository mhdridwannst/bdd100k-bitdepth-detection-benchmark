# BDD100K Object Detection Robustness Benchmark: Image Quantization, Bilateral Filtering & CLAHE

A systematic benchmark evaluating the robustness of a pre-trained **Faster R-CNN (MMDetection)** detector across **31 image preprocessing scenarios** on the full **BDD100K validation set (10,000 images, 185,526 ground-truth objects, 10 classes)**.

This study investigates how bit-depth reduction (**2-bit to 8-bit quantization**) degrades real-world autonomous driving perception, whether classical signal/image restoration (**Bilateral Filter** & **YUV-CLAHE**) recovers detection accuracy, and how **pipeline execution order (`Quantize → Filter` vs. `Filter → Quantize`)** affects performance.

---

## Key Findings

* **Optimal Bit-Depth Sweet Spot (5–6 bit):** Pure **6-bit quantization** retains **99.93%** of full 8-bit baseline accuracy (`29.29%` vs `29.31%` mAP) while saving **25.0%** raw bit depth. **5-bit** retains **98.70%** (`28.93%` mAP) with **37.5%** bit savings.
* **Pipeline Order Matters Significantly at Low Bit-Depths:** Applying **Bilateral Filtering *after* quantization (`K+F`)** consistently outperforms filtering *before* quantization (`F+K`) at 2–4 bit by **+2.02 to +4.03 mAP points**, as post-quantization smoothing suppresses false contours (*color banding*) rather than blurring details prior to hard quantization.
* **CLAHE Helps Only Under Extreme Compression (2-bit):** `Kuant_2bit_Filter_HE` achieves the highest 2-bit score (**15.43% mAP**, **+1.02 pp** over raw 2-bit) by expanding collapsed luminance levels. At ≥4-bit, CLAHE introduces contrast *domain shift* that slightly reduces mAP.
* **False Positive Surge under Severe Quantization:** At 2-bit, total detections spike by **+24.5%** (`457,478` vs `367,416`) while mean confidence drops from `0.4592` to `0.3044`—confirming that quantization banding triggers false-positive edge detections.

---

## Benchmark Summary (COCO `mAP@[0.50:0.95]` on 10,000 Images)

*Non-quantized references:* **`1_Baseline`** = **29.31% mAP** (`54.44%` AP50, `27.08%` AP75) | **`2_Filter`** = **28.56% mAP** | **`3_HE`** = **28.10% mAP**

| Bit Depth | Raw Bit Savings | Pure Quant (`Kuant`) | Quant → Filter (`K+F`) | Filter → Quant (`F+K`) | Quant → Filter → HE (`K+F+HE`) | Best Pipeline |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2-bit** (4 lv) | 75.0% | 14.41% | 14.91% | 11.27% | **15.43%** | `K+F+HE` |
| **3-bit** (8 lv) | 62.5% | 22.62% | **23.50%** | 19.47% | 22.90% | `K+F` |
| **4-bit** (16 lv) | 50.0% | 26.88% | **27.14%** | 25.12% | 25.71% | `K+F` |
| **5-bit** (32 lv) | 37.5% | **28.93%** | 28.40% | 27.86% | 27.25% | `Kuant` |
| **6-bit** (64 lv) | 25.0% | **29.29%** | 28.60% | 28.56% | 27.63% | `Kuant` |
| **7-bit** (128 lv) | 12.5% | **29.32%** | 28.58% | 28.58% | 27.83% | `Kuant` |
| **8-bit** (256 lv) | 0.0% | **29.31%** | 28.56% | 28.56% | 27.84% | `Kuant` |

Full 31-scenario metrics (`AP50`, `AP75`, `AP_Small`, `AP_Medium`, `AP_Large`, total detections, and confidence scores) are available in [`results/Rekap_Lengkap_mAP.csv`](results/Rekap_Lengkap_mAP.csv).

---

## Visual & Luminance Analysis

### Luminance Histogram & CDF (Baseline vs. CLAHE)
![Histogram Baseline vs CLAHE](assets/Histogram_CDF_Baseline_vs_3HE.png)

### Luminance Recovery under Extreme 2-bit Quantization
![Histogram 2-bit vs 2-bit Filter HE](assets/Histogram_CDF_Kuant2bit_vs_Kuant2bitFilterHE.png)

### Qualitative Detection Samples (Daytime, Dawn/Dusk & Night)

| Condition | `1_Baseline` (29.31% mAP) | Extreme Low-Bit / Degraded | Recovery / Restored |
| :--- | :---: | :---: | :---: |
| **Daytime** | ![Day Baseline](assets/samples/1_Baseline_b1c9c847-3bda4659.jpg) | ![Day 2-bit F+HE](assets/samples/Kuant_2bit_Filter_HE_b1c9c847-3bda4659.jpg)<br>*`Kuant_2bit_Filter_HE` (15.43%)* | ![Day CLAHE](assets/samples/3_HE_b1c9c847-3bda4659.jpg)<br>*`3_HE` (28.10%)* |
| **Dawn/Dusk** | ![Dusk Baseline](assets/samples/1_Baseline_b1ceb32e-51852abe.jpg) | ![Dusk F+K 2-bit](assets/samples/Filter_Kuant_2bit_b1ceb32e-51852abe.jpg)<br>*`Filter_Kuant_2bit` (11.27% — lowest)* | ![Dusk K+F+HE 2-bit](assets/samples/Kuant_2bit_Filter_HE_b1ceb32e-51852abe.jpg)<br>*`Kuant_2bit_Filter_HE` (15.43% — best 2-bit)* |
| **Night** | ![Night Baseline](assets/samples/1_Baseline_b1c81faa-c80764c5.jpg) | ![Night F+K 2-bit](assets/samples/Filter_Kuant_2bit_b1c81faa-c80764c5.jpg)<br>*`Filter_Kuant_2bit` (11.27% — lowest)* | ![Night K+F+HE 2-bit](assets/samples/Kuant_2bit_Filter_HE_b1c81faa-c80764c5.jpg)<br>*`Kuant_2bit_Filter_HE` (15.43% — best 2-bit)* |

*(Evaluated across all three official BDD100K `timeofday` categories: `daytime`, `dawn/dusk`, and `night`.)*

---

## Methodology & Tech Stack

* **Dataset:** BDD100K Validation Set (`10,000` images, `1280×720` RGB, `10` object classes)
* **Model:** Pre-trained Faster R-CNN via **MMDetection** (`mmcv`, `mmdet`), evaluated without fine-tuning
* **Preprocessing Pipelines:**
  * Uniform RGB Quantization ($2^b$ levels, $b \in \{2,\dots,8\}$)
  * Bilateral Filter (`d=5`, `sigmaColor=75`, `sigmaSpace=75`)
  * YUV-space CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)` on luminance channel `Y`)
* **Evaluation:** Official COCO metrics via `pycocotools` (`mAP@[0.50:0.95]`, `AP50`, `AP75`, `AP_S/M/L`)
* **Compute:** Google Colab Pro (NVIDIA L4/T4 GPU) with modular checkpointed inference scripts

---

## Reproducibility

1. Download the BDD100K validation images and `bdd100k_labels_images_val.json` from the official BDD100K / Kaggle repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
